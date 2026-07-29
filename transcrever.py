#!/usr/bin/env python3
"""
Transcreve todos os vídeos encontrados neste diretório (e subpastas) para
arquivos .txt, usando o modelo Whisper (via faster-whisper), rodando
localmente na CPU.

Por padrão, procura vídeos a partir do diretório de trabalho atual (não da
pasta onde este script está salvo) — então rode a partir da pasta que
contém os vídeos, ou passe o caminho explicitamente.

Uso:
    python3 transcrever.py                 # transcreve tudo que faltar (a partir do cwd)
    python3 transcrever.py --force         # re-transcreve mesmo o que já tem .txt
    python3 transcrever.py --model small   # usa outro tamanho de modelo
    python3 transcrever.py "/caminho/para/InteligenciaColetiva"   # pasta específica
    python3 transcrever.py "DA - DragonFly Algorithm"   # só uma pasta/arquivo específico
"""

import argparse
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".wmv", ".m4v"}
ROOT_DIR = Path.cwd()


def formatar_timestamp(segundos: float) -> str:
    horas = int(segundos // 3600)
    minutos = int((segundos % 3600) // 60)
    segs = segundos % 60
    return f"{horas:02d}:{minutos:02d}:{segs:06.3f}"


def encontrar_videos(caminhos: list[str]) -> list[Path]:
    alvos = [Path(c).resolve() for c in caminhos] if caminhos else [ROOT_DIR]
    videos = []
    for alvo in alvos:
        if alvo.is_file() and alvo.suffix.lower() in VIDEO_EXTENSIONS:
            videos.append(alvo)
        elif alvo.is_dir():
            videos.extend(
                p.resolve() for p in sorted(alvo.rglob("*"))
                if p.suffix.lower() in VIDEO_EXTENSIONS
            )
    return sorted(set(videos))


def caminho_exibicao(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def transcrever_video(model: WhisperModel, video_path: Path) -> None:
    txt_path = video_path.with_suffix(".txt")
    print(f"\n=== {caminho_exibicao(video_path)} ===")

    inicio = time.time()
    segments, info = model.transcribe(
        str(video_path),
        language="pt",
        beam_size=5,
        vad_filter=True,  # ignora trechos de silêncio
    )

    print(f"Idioma detectado: {info.language} (confiança {info.language_probability:.2f})")
    print("Transcrevendo... (isso pode demorar bastante em CPU)")

    linhas = []
    texto_completo = []
    for segment in segments:
        inicio_ts = formatar_timestamp(segment.start)
        fim_ts = formatar_timestamp(segment.end)
        linhas.append(f"[{inicio_ts} -> {fim_ts}] {segment.text.strip()}")
        texto_completo.append(segment.text.strip())
        print(f"  [{inicio_ts}] {segment.text.strip()}")

    conteudo = (
        f"Transcrição de: {video_path.name}\n"
        f"{'=' * 60}\n\n"
        f"--- Texto completo ---\n\n"
        f"{' '.join(texto_completo)}\n\n"
        f"--- Transcrição com marcação de tempo ---\n\n"
        + "\n".join(linhas)
        + "\n"
    )

    txt_path.write_text(conteudo, encoding="utf-8")
    duracao = time.time() - inicio
    print(f"Salvo em: {caminho_exibicao(txt_path)}  (levou {duracao:.1f}s)")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Transcreve vídeos de aula para texto.")
    parser.add_argument(
        "caminhos", nargs="*",
        help="Pastas ou arquivos de vídeo específicos (padrão: todo o diretório atual)."
    )
    parser.add_argument(
        "--model", default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Tamanho do modelo Whisper (padrão: medium)."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-transcreve mesmo vídeos que já possuem um .txt correspondente."
    )
    args = parser.parse_args()

    videos = encontrar_videos(args.caminhos)
    if not videos:
        print("Nenhum vídeo encontrado.")
        sys.exit(0)

    pendentes = [v for v in videos if args.force or not v.with_suffix(".txt").exists()]
    ja_feitos = len(videos) - len(pendentes)
    print(f"Encontrados {len(videos)} vídeo(s). {ja_feitos} já transcrito(s), {len(pendentes)} a processar.")

    if not pendentes:
        print("Nada a fazer. Use --force para re-transcrever.")
        return

    print(f"Carregando modelo Whisper '{args.model}' (CPU, int8)...")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")

    inicio_total = time.time()
    for i, video in enumerate(pendentes, 1):
        print(f"\n[{i}/{len(pendentes)}]", end=" ")
        try:
            transcrever_video(model, video)
        except Exception as e:
            print(f"ERRO ao transcrever {video}: {e}")

    print(f"\nConcluído em {(time.time() - inicio_total) / 60:.1f} minutos.")


if __name__ == "__main__":
    main()
