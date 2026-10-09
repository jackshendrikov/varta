"""Детерміноване знеособлення tracked-артефактів: синтетичні коди й контакти зі збереженням зв'язків."""

import argparse
import csv
import json
import random
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final

from varta.domain.identifiers import MASKED_SUPPLIER_NAME

csv.field_size_limit(10_000_000)

SEED: Final[int] = 42
LEGAL_ENTITY_LENGTH: Final[int] = 8
PERSON_SCHEMES: Final[frozenset[str]] = frozenset({"UA-EDR", "UA-IPN"})
ORG_ID_COLUMNS: Final[tuple[str, ...]] = ("buyer_id", "procuring_entity_id", "supplier_id", "bidder_id")

# Реальний РНОКПП починається з кількості діб від 31.12.1899, тож префікс 99… неможливий для живої особи
SYNTHETIC_DIGIT_PREFIX: Final[str] = "99"
SYNTHETIC_PASSPORT_LETTER: Final[str] = "Я"
MASKED_NAME_EN: Final[str] = "Individual entrepreneur"
SYNTHETIC_STREET: Final[str] = "вул. Синтетична, 1"
SYNTHETIC_POSTAL: Final[str] = "00000"
SYNTHETIC_DOMAIN: Final[str] = "example.invalid"
REDACTED_PERSON: Final[str] = "[ПІБ приховано]"
REDACTED_NUMBER: Final[str] = "[номер приховано]"

CONTACT_NAME_KEYS: Final[frozenset[str]] = frozenset({"name", "name_en", "name_ru"})
FREE_TEXT_KEYS: Final[frozenset[str]] = frozenset({"description", "title", "title_en", "title_ru", "text", "message"})

EMAIL_PATTERN: Final = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")
PHONE_PATTERN: Final = re.compile(r"(?<![\w/.\-])(?:\+?38)?[\s(-]*0\d{2}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?![\w/\-])")
LONG_NUMBER_PATTERN: Final = re.compile(r"(?<![\w/.\-])\d{9,}(?![\w/\-])")
ABSOLUTE_PATH_PATTERN: Final = re.compile(r"[A-Za-z]:[\\/]+Users|/Users/\w|/home/\w")
FULL_NAME_PATTERN: Final = re.compile(
    r"[А-ЯІЇЄҐ][а-яіїєґ'’]+\s+[А-ЯІЇЄҐ][а-яіїєґ'’]+\s+[А-ЯІЇЄҐ][а-яіїєґ'’]+(?:ович|евич|йович|івна|ївна|ична|ич)(?!\w)"
)
_RESERVED_EMAIL_DOMAINS: Final = re.compile(r"(?:^|\.)(?:example\.[a-z]+|invalid|test|localhost)$", re.IGNORECASE)
_SYNTHETIC_PHONE: Final = re.compile(r"\+3800000\d{5}")
_SYNTHETIC_ALIAS: Final = re.compile(r"Контактна особа \d+|Contact person \d+")
_LEGAL_FORM: Final = re.compile(
    r"[\"«»“”]|(?<!\w)(?:ТОВ|ТзОВ|ПП|ПАТ|АТ|ПрАТ|КП|ДП|ТДВ|ФГ|ОСББ|НПП|ВКФ|ТОВАРИСТВО|ПІДПРИЄМСТВО|УСТАНОВА|ЦЕНТР"
    r"|КОМПАНІЯ|КОРПОРАЦІЯ|АСОЦІАЦІЯ|КООПЕРАТИВ|ФОНД|ЛІЦЕЙ|ШКОЛА|ЛІКАРНЯ|УНІВЕРСИТЕТ|ГІМНАЗІЯ|LLC|LTD|GMBH)(?!\w)",
    re.IGNORECASE,
)
_ID_SEPARATOR: Final = re.compile(r"(\s*[/,;]\s*)")
_SOLE_TRADER: Final = re.compile(r"(?<!\w)(?:ФОП|фізична\s+особа)", re.IGNORECASE)


def _digit_prefix(length: int) -> str:
    """Повертає службовий префікс синтетичного коду: для 9 цифр довший, бо паспорт-картка не має дат."""
    return SYNTHETIC_DIGIT_PREFIX + "9" * (length == LEGAL_ENTITY_LENGTH + 1)


def is_personal_identifier(code: str) -> bool:
    """Визначає код, що не є кодом юрособи: РНОКПП, паспорт або невалідна форма."""
    value = code.strip()
    if not value:
        return False
    return not (value.isdigit() and len(value) <= LEGAL_ENTITY_LENGTH)


def is_synthetic_identifier(code: str) -> bool:
    """Визначає код, що вже є синтетичним (ідемпотентність повторного знеособлення)."""
    value = code.strip()
    letters = {char for char in value if char.isalpha()}
    if letters:
        return letters == {SYNTHETIC_PASSPORT_LETTER}
    if not value.isdigit():
        return False
    return value.startswith(_digit_prefix(len(value)))


def is_natural_person_name(name: str) -> bool:
    """Визначає назву контрагента, що не має ознак юрособи або містить ознаку ФОП."""
    if name == MASKED_SUPPLIER_NAME:
        return False
    return bool(_SOLE_TRADER.search(name)) or not _LEGAL_FORM.search(name)


def is_reserved_email(email: str) -> bool:
    """Визначає адресу в зарезервованому домені (example.*, .invalid, .test)."""
    return bool(_RESERVED_EMAIL_DOMAINS.search(email.rsplit("@", 1)[-1]))


class IdentifierSynthesizer:
    """Видає синтетичні коди тієї ж довжини й форми; той самий оригінал завжди дає той самий код."""

    def __init__(self, seed: int = SEED) -> None:
        """Ініціалізує детермінований генератор: код не залежить від оригіналу, тож незворотний."""
        self._rng = random.Random(seed)
        self._mapping: dict[str, str] = {}
        self._used: set[str] = set()

    def synthesize(self, code: str) -> str:
        """Замінює код синтетичним зі збереженням довжини, розрядів, літер і крайніх пробілів."""
        core = code.strip()
        if is_synthetic_identifier(core):
            self._used.add(core)
            return code
        lead = code[: len(code) - len(code.lstrip())]
        trail = code[len(code.rstrip()) :]
        if core not in self._mapping:
            self._mapping[core] = self._draw(core)
        return f"{lead}{self._mapping[core]}{trail}"

    def _draw(self, core: str) -> str:
        """Генерує унікальний код за шаблоном оригіналу: цифри, літери та розділювачі зберігаються за типом."""
        prefix = _digit_prefix(len(core)) if core.isdigit() else ""
        for _ in range(10_000):
            chars = [
                self._rng.choice("0123456789")
                if char.isdigit()
                else SYNTHETIC_PASSPORT_LETTER
                if char.isalpha()
                else char
                for char in core
            ]
            candidate = prefix + "".join(chars)[len(prefix) :]
            if candidate not in self._used:
                self._used.add(candidate)
                return candidate
        raise RuntimeError("простір синтетичних кодів вичерпано")


class FixtureSanitizer:
    """Знеособлює JSON/CSV: коди, назви ФОП, контакти й текст; stats рахує лише реальні заміни."""

    def __init__(self, seed: int = SEED) -> None:
        """Ініціалізує синтезатор кодів і таблиці псевдонімів для збереження зв'язків між записами."""
        self._ids = IdentifierSynthesizer(seed)
        self._aliases: dict[str, dict[str, str]] = {}
        self.stats: Counter[str] = Counter()

    def sanitize_document(self, node: Any) -> Any:  # noqa: ANN401 - довільний JSON
        """Знеособлює дерево JSON на місці й повертає його."""
        if isinstance(node, dict):
            if isinstance(node.get("identifier"), dict):
                self._party(node)
            for key, value in node.items():
                if key == "contactPoint" and isinstance(value, dict):
                    self._contact(value)
                elif isinstance(value, str):
                    node[key] = self._text(key, value)
                else:
                    self.sanitize_document(value)
        elif isinstance(node, list):
            for index, value in enumerate(node):
                if isinstance(value, str):
                    node[index] = self._text(None, value)
                else:
                    self.sanitize_document(value)
        return node

    def sanitize_org_id(self, value: str) -> str:
        """Замінює код організації з CSV, якщо це не код юрособи."""
        parts = _ID_SEPARATOR.split(value)  # у колонці може бути кілька кодів через «/», «,» або «;»
        for index in range(0, len(parts), 2):
            if parts[index].strip() and is_personal_identifier(parts[index]):
                replaced = self._ids.synthesize(parts[index])
                if replaced != parts[index]:
                    parts[index] = replaced
                    self.stats["csv_org_identifier"] += 1
        return "".join(parts)

    def sanitize_manual_review_row(self, row: dict[str, str]) -> dict[str, str]:
        """Знеособлює рядок ручної розмітки: назву ФОП, вільний текст і reviewer."""
        name = row.get("supplier_name", "")
        if name and row.get("supplier_name_masked") != "true" and is_natural_person_name(name):
            row["supplier_name"] = MASKED_SUPPLIER_NAME
            row["supplier_name_masked"] = "true"
            self.stats["manual_review_supplier_name"] += 1
        reviewer = row.get("reviewer", "")
        if reviewer and not re.fullmatch(r"[a-z_]+", reviewer):
            row["reviewer"] = "reviewer"
            self.stats["manual_review_reviewer"] += 1
        note = row.get("note", "")
        cleaned = self._free_text(note, "manual_review_note")
        if cleaned != note:
            row["note"] = cleaned
        return row

    def sanitize_json_file(self, path: Path) -> bool:
        """Переписує JSON-файл на місці; повертає True, якщо вміст змінився."""
        original = path.read_text(encoding="utf-8")
        document = self.sanitize_document(json.loads(original))
        updated = json.dumps(document, ensure_ascii=False, indent=2)
        if original.endswith("\n"):
            updated += "\n"
        if updated == original:
            return False
        path.write_text(updated, encoding="utf-8", newline="\n")
        return True

    def sanitize_csv_file(self, path: Path, row_hook: Callable[[dict[str, str]], dict[str, str]] | None = None) -> bool:
        """Переписує CSV на місці: коди організацій або довільний row_hook; True, якщо вміст змінився."""
        original = path.read_text(encoding="utf-8")
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or ())
            rows = [self._csv_row(row, row_hook) for row in reader]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        return path.read_text(encoding="utf-8") != original

    def _csv_row(
        self, row: dict[str, str], row_hook: Callable[[dict[str, str]], dict[str, str]] | None
    ) -> dict[str, str]:
        """Обробляє один CSV-рядок: колонки кодів організацій та, за потреби, спеціалізований хук."""
        for column in ORG_ID_COLUMNS:
            if column in row:
                row[column] = self.sanitize_org_id(row[column])
        return row_hook(row) if row_hook else row

    def _party(self, node: dict[str, Any]) -> None:
        """Знеособлює сторону процедури з особистим кодом: код, назви й вулицю з індексом."""
        identifier: dict[str, Any] = node["identifier"]
        raw = identifier.get("id")
        if (
            identifier.get("scheme") not in PERSON_SCHEMES
            or not isinstance(raw, str)
            or not is_personal_identifier(raw)
        ):
            return
        synthetic = self._ids.synthesize(raw)
        if synthetic != raw:
            identifier["id"] = synthetic
            self.stats["party_identifier"] += 1
        for container, key, value in (
            (identifier, "legalName", MASKED_SUPPLIER_NAME),
            (identifier, "legalName_en", MASKED_NAME_EN),
            (node, "name", MASKED_SUPPLIER_NAME),
            (node, "name_en", MASKED_NAME_EN),
        ):
            if isinstance(container.get(key), str) and container[key] != value:
                container[key] = value
                self.stats["party_name"] += 1
        address = node.get("address")
        if isinstance(address, dict):
            for key, value in (("streetAddress", SYNTHETIC_STREET), ("postalCode", SYNTHETIC_POSTAL)):
                if isinstance(address.get(key), str) and address[key] != value:
                    address[key] = value
                    self.stats["party_address"] += 1

    def _contact(self, contact: dict[str, Any]) -> None:
        """Знеособлює контактну особу: імена, пошту, телефони й посилання замінюються псевдонімами."""
        for key, value in contact.items():
            if not isinstance(value, str) or not value:
                continue
            if key in CONTACT_NAME_KEYS:
                contact[key] = self._alias(f"contact_{key}", value, _name_template(key), _is_synthetic_alias)
            elif key == "email":
                contact[key] = self._alias("email", value, f"contact{{n}}@{SYNTHETIC_DOMAIN}", is_reserved_email)
            elif key in {"telephone", "faxNumber"}:
                contact[key] = self._alias("phone", value, "+3800000{n:05d}", _SYNTHETIC_PHONE.fullmatch)
            elif key == "url":
                contact[key] = self._alias("url", value, f"https://{SYNTHETIC_DOMAIN}/contact/{{n}}", _is_reserved_url)
            else:
                contact[key] = self._text(key, value)

    def _text(self, key: str | None, value: str) -> str:
        """Замінює пошту (скрізь) і телефони (у вільному тексті) у рядку."""
        if "@" in value:
            value = EMAIL_PATTERN.sub(self._email_match, value)
        if key in FREE_TEXT_KEYS:
            value = PHONE_PATTERN.sub(self._phone_match, value)
        return value

    def _email_match(self, match: re.Match[str]) -> str:
        """Підставляє псевдонім пошти для знайденої адреси."""
        email = match.group()
        return self._alias("email", email, f"contact{{n}}@{SYNTHETIC_DOMAIN}", is_reserved_email)

    def _phone_match(self, match: re.Match[str]) -> str:
        """Підставляє псевдонім телефону для знайденого номера."""
        return self._alias("phone", match.group(), "+3800000{n:05d}", _SYNTHETIC_PHONE.fullmatch)

    def _free_text(self, text: str, rule: str) -> str:
        """Прибирає з вільного тексту пошту, телефони, довгі номери й ПІБ за прізвищем-ім'ям-по батькові."""
        cleaned = EMAIL_PATTERN.sub(self._email_match, text)
        cleaned = PHONE_PATTERN.sub(self._phone_match, cleaned)
        cleaned = LONG_NUMBER_PATTERN.sub(REDACTED_NUMBER, cleaned)
        cleaned = FULL_NAME_PATTERN.sub(REDACTED_PERSON, cleaned)
        if cleaned != text:
            self.stats[rule] += 1
        return cleaned

    def _alias(self, kind: str, original: str, template: str, is_synthetic: Callable[[str], object]) -> str:
        """Повертає стабільний псевдонім значення; вже синтетичні значення не чіпає."""
        if is_synthetic(original):
            return original
        table = self._aliases.setdefault(kind, {})
        if original not in table:
            table[original] = template.format(n=len(table) + 1)
        self.stats[kind] += 1
        return table[original]


def _name_template(key: str) -> str:
    """Підбирає шаблон псевдоніма контактної особи за мовною версією поля."""
    return "Contact person {n}" if key == "name_en" else "Контактна особа {n}"


def _is_synthetic_alias(value: str) -> bool:
    """Визначає, чи ім'я контактної особи вже є псевдонімом."""
    return bool(_SYNTHETIC_ALIAS.fullmatch(value))


def _is_reserved_url(value: str) -> bool:
    """Визначає посилання в зарезервованому домені."""
    return value.startswith(f"https://{SYNTHETIC_DOMAIN}/")


def count_by_rule(stats: Mapping[str, int]) -> dict[str, int]:
    """Повертає лічильники правил без нульових значень, відсортовані за назвою."""
    return {rule: count for rule, count in sorted(stats.items()) if count}


def relativize_text(text: str, root: Path) -> str:
    """Замінює абсолютні шляхи під коренем репозиторію на відносні (з прямими слешами)."""
    parts = [re.escape(part.strip("\\/")) for part in root.parts if part.strip("\\/")]
    root_pattern = r"[\\/]+".join(parts)
    prefix = re.compile(root_pattern + r"[\\/]+(?P<rest>[^\"\s,]*)", re.IGNORECASE)
    return prefix.sub(lambda match: re.sub(r"[\\/]+", "/", match.group("rest")), text)


def _tracked_text_files(root: Path) -> list[Path]:
    """Повертає tracked-текст поза фікстурами, де можливі шляхи (звіти й нотатки)."""
    listing = subprocess.run(  # noqa: S603
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    names = listing.stdout.split("\0")[:-1]
    return [
        root / name
        for name in names
        if Path(name).suffix in {".json", ".md", ".txt"} and not name.startswith("tests/fixtures/")
    ]


def sanitize_tree(root: Path, sanitizer: FixtureSanitizer) -> list[Path]:
    """Знеособлює tracked-фікстури, ручну розмітку й шляхи на місці у фіксованому порядку; повертає змінені файли."""
    fixtures = root / "tests" / "fixtures"
    changed: list[Path] = []
    for path in sorted(fixtures.rglob("*.json")):
        if sanitizer.sanitize_json_file(path):
            changed.append(path)
    for path in sorted(fixtures.glob("sample_tenders_*.csv")):
        if sanitizer.sanitize_csv_file(path):
            changed.append(path)
    for path in _tracked_text_files(root):
        original = path.read_text(encoding="utf-8")
        if not ABSOLUTE_PATH_PATTERN.search(original):
            continue
        updated = relativize_text(original, root)
        if updated != original:
            path.write_text(updated, encoding="utf-8", newline="\n")
            changed.append(path)
    review = root / "data" / "external" / "manual_review.csv"
    if review.exists() and sanitizer.sanitize_csv_file(review, sanitizer.sanitize_manual_review_row):
        changed.append(review)
    return changed


def main(argv: list[str]) -> int:
    """Знеособлює існуючі tracked-фікстури на місці й друкує лічильники правил без значень."""
    argparse.ArgumentParser().parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    sanitizer = FixtureSanitizer()
    changed = sanitize_tree(root, sanitizer)
    for path in changed:
        print(f"\t{path.relative_to(root).as_posix()}")
    print(f"змінено файлів: {len(changed)}; заміни: {count_by_rule(sanitizer.stats)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
