"""Нормализация извлечённого текста: убирает артефакты распознавания.

Правила намеренно осторожные: не трогаем смысл, только очевидные дефекты.

    python normalize_texts.py --dry-run     # показать примеры, ничего не менять
    python normalize_texts.py              # применить к кэшу (с резервной копией)
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "markdown_cache"
BACKUP = ROOT / "markdown_cache_original"

# Аббревиатуры и слова, регистр которых трогать нельзя
KEEP = {
    "фстэк", "фсб", "мвд", "мчс", "гост", "гост", "скзи", "асу", "аис", "гис", "кии",
    "пдн", "испдн", "рф", "сша", "ооо", "пао", "ао", "нии", "окпд", "егис", "смарт",
    "рсчс", "апк", "кпк", "фз", "нпа", "сзи", "свт", "ти", "аист", "ария",
}


def fix_case_word(word: str) -> str:
    """Правит только явные сбои регистра внутри слова: «одноГо» -> «одного».

    Слово не трогаем, если оно похоже на аббревиатуру (есть две и более
    заглавных подряд), если это аббревиатура из списка или если заглавная
    стоит первой (обычное начало предложения).
    """
    low = word.lower()
    if low in KEEP:
        return word
    # Латиницу с заглавной внутри не трогаем: это идентификатор или camelCase
    if re.search(r"[A-Za-z]", word) and re.search(r"[A-Z]", word[1:]):
        return word
    letters = [ch for ch in word if ch.isalpha()]
    if len(letters) < 4:
        return word
    capitals = [i for i, ch in enumerate(letters) if ch.isupper()]
    if len(capitals) != 1 or capitals[0] == 0:
        return word
    # Одна заглавная внутри слова при остальных строчных: похоже на сбой
    if sum(1 for ch in letters if ch.islower()) >= len(letters) - 1:
        return low
    return word


def is_technical(line: str) -> bool:
    """Строки с кодом, формулами и схемами не нормализуем."""
    if "::=" in line or "{" in line or "}" in line:
        return True
    if line.lstrip().startswith("|") or "\t" in line:
        return True
    symbols = sum(1 for ch in line if not ch.isalnum() and ch not in " .,;:-—()«»\"'")
    return symbols > len(line) * 0.25


def normalize(text: str) -> str:
    text = re.sub(r"-{2,}\s*Страница\s+\d+\s*-{2,}", " ", text, flags=re.I)
    lines = []
    for line in text.splitlines():
        if is_technical(line):
            lines.append(line)
            continue
        line = re.sub(r"[А-Яа-яЁёA-Za-z]+", lambda m: fix_case_word(m.group(0)), line)
        line = re.sub(r"[ \t]{2,}", " ", line)
        line = re.sub(r"\s+([,;:.])", r"\1", line)
        line = re.sub(r"\.{2,}", ".", line)
        lines.append(line)
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", type=int, default=3)
    args = parser.parse_args()

    files = sorted(CACHE.glob("*.md"))
    if args.limit:
        files = files[:args.limit]
    print(f"файлов в кэше: {len(files)}")

    shown = 0
    changed = 0
    for path in files:
        original = path.read_text(encoding="utf-8", errors="ignore")
        cleaned = normalize(original)
        if cleaned != original:
            changed += 1
        if args.show and shown < args.show and cleaned != original:
            # показываем первое место расхождения
            for a, b in zip(original.splitlines(), cleaned.splitlines()):
                if a != b:
                    print("\n--- было ---")
                    print(a[:220])
                    print("--- стало ---")
                    print(b[:220])
                    shown += 1
                    break
        if not args.dry_run:
            if not BACKUP.exists():
                BACKUP.mkdir()
                print(f"резервная копия: {BACKUP}")
            backup_path = BACKUP / path.name
            if not backup_path.exists():
                shutil.copy2(path, backup_path)
            path.write_text(cleaned, encoding="utf-8")

    print(f"\nизменено файлов: {changed} из {len(files)}"
          + (" (пробный запуск, ничего не записано)" if args.dry_run else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
