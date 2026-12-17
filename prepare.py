import re
from pathlib import Path

from razdel import sentenize
from ruaccent import RUAccent

BASE_DIR = Path(__file__).resolve().parent

# ================= НАСТРОЙКИ =================
# Модель ruaccent: 'tiny' (быстро, ~512МБ ОЗУ) или 'turbo3.1' (качественнее, ~2ГБ ОЗУ)
ACCENT_MODEL = 'turbo3.1'
USE_DICT = True  # Использовать словарь для точности

# Словарь замен для специфических слов (формат: {'слово': 'сл+ово'})
# Ключи должны быть в нижнем регистре: ruaccent ищет их через word.lower().
CUSTOM_ACCENTS = {
    # Пример: {'замок': 'з+амок'}  # если контекст требует
    'мэриан': 'М+эриан',
    'уиггинс': 'У+иггинс',
    'джабраил': 'Джабра+ил',
    'фаришта': 'Фар+ишта',
    'саладин': 'Салад+ин',
    'чамча': 'Чамч+а',
}
CURLY_FILE = BASE_DIR / 'input' / 'notes' / 'notes_curly.txt'  # Сноски вида {1}
SQUARE_FILE = BASE_DIR / 'input' / 'notes' / 'notes_square.txt'  # Примечания вида [1]
LEGACY_SQUARE_FILE = BASE_DIR / 'temp' / 'notes_square.txt'  # Старое расположение


# =============================================

UNITS = {
    0: 'ноль',
    1: 'один',
    2: 'два',
    3: 'три',
    4: 'четыре',
    5: 'пять',
    6: 'шесть',
    7: 'семь',
    8: 'восемь',
    9: 'девять',
}
UNITS_FEMININE = {1: 'одна', 2: 'две'}
TEENS = {
    10: 'десять',
    11: 'одиннадцать',
    12: 'двенадцать',
    13: 'тринадцать',
    14: 'четырнадцать',
    15: 'пятнадцать',
    16: 'шестнадцать',
    17: 'семнадцать',
    18: 'восемнадцать',
    19: 'девятнадцать',
}
TENS = {
    2: 'двадцать',
    3: 'тридцать',
    4: 'сорок',
    5: 'пятьдесят',
    6: 'шестьдесят',
    7: 'семьдесят',
    8: 'восемьдесят',
    9: 'девяносто',
}
HUNDREDS = {
    1: 'сто',
    2: 'двести',
    3: 'триста',
    4: 'четыреста',
    5: 'пятьсот',
    6: 'шестьсот',
    7: 'семьсот',
    8: 'восемьсот',
    9: 'девятьсот',
}
SCALES = (
    (('тысяча', 'тысячи', 'тысяч'), True),
    (('миллион', 'миллиона', 'миллионов'), False),
    (('миллиард', 'миллиарда', 'миллиардов'), False),
    (('триллион', 'триллиона', 'триллионов'), False),
    (('квадриллион', 'квадриллиона', 'квадриллионов'), False),
    (('квинтиллион', 'квинтиллиона', 'квинтиллионов'), False),
)


def read_text_file(path):
    """Читает текст с поддержкой UTF-8 (включая BOM) и CP1251."""
    path = Path(path)
    for encoding in ('utf-8-sig', 'utf-8', 'cp1251'):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError('unknown', b'', 0, 1, f'Cannot decode {path}')


def load_notes(path, known_ids=None):
    """Парсит файл сносок: номер на строке -> текст.

    known_ids (если передан) помогает отличить настоящие номера сносок от
    числовых строк внутри текста сноски.
    """
    notes = {}
    current_id = None
    current_text = []
    previous_blank = True
    path = Path(path)
    known_ids = {str(item) for item in known_ids} if known_ids is not None else None

    def is_note_id(stripped, last_id):
        if not stripped.isdigit():
            return False
        if known_ids is not None and stripped in known_ids:
            return True
        if last_id is None or previous_blank:
            return True
        try:
            candidate = int(stripped)
            last = int(last_id)
        except ValueError:
            return False
        # Даже без маркеров считаем строку номером только при небольшом
        # возрастании, чтобы годы/числа в тексте сноски не ломали разбор.
        return 0 < candidate <= last + 100

    def save_current():
        if current_id and current_text:
            clean = re.sub(r'\s+', ' ', ' '.join(current_text))
            notes[current_id] = clean

    try:
        text = read_text_file(path)
    except FileNotFoundError:
        print(f"⚠ Файл {path} не найден")
        return notes
    except OSError as error:
        print(f"⚠ Не удалось прочитать файл {path}: {error}")
        return notes

    for line in text.splitlines():
        stripped = line.strip()
        if is_note_id(stripped, current_id):
            save_current()
            current_id = stripped
            current_text = []
            previous_blank = False
        elif stripped:
            if current_id is not None:
                current_text.append(stripped)
            previous_blank = False
        else:
            previous_blank = True

    # Последняя запись
    save_current()
    return notes


def choose_plural(number, forms):
    remainder_100 = number % 100
    remainder_10 = number % 10
    if 11 <= remainder_100 <= 14:
        return forms[2]
    if remainder_10 == 1:
        return forms[0]
    if 2 <= remainder_10 <= 4:
        return forms[1]
    return forms[2]


def triplet_to_words(number, feminine=False):
    words = []
    hundreds = number // 100
    tens_units = number % 100
    tens = tens_units // 10
    units = tens_units % 10

    if hundreds:
        words.append(HUNDREDS[hundreds])

    if 10 <= tens_units <= 19:
        words.append(TEENS[tens_units])
    else:
        if tens:
            words.append(TENS[tens])
        if units:
            if feminine and units in UNITS_FEMININE:
                words.append(UNITS_FEMININE[units])
            else:
                words.append(UNITS[units])

    return words


def number_to_words(number):
    number = int(number)
    if number == 0:
        return UNITS[0]

    if number < 0:
        return f"минус {number_to_words(abs(number))}"

    original = number
    words = []
    chunks = []
    while number:
        chunks.append(number % 1000)
        number //= 1000

    if len(chunks) - 1 > len(SCALES):
        # Экзотически огромные числа читаем по цифрам, чтобы не падать.
        return ' '.join(UNITS[int(digit)] for digit in str(original))

    for index in range(len(chunks) - 1, -1, -1):
        chunk = chunks[index]
        if not chunk:
            continue

        if index == 0:
            words.extend(triplet_to_words(chunk))
            continue

        forms, feminine = SCALES[index - 1]
        words.extend(triplet_to_words(chunk, feminine=feminine))
        words.append(choose_plural(chunk, forms))

    return ' '.join(words)


def normalize_number_ranges(text):
    def replace_range(match):
        start, end = match.groups()
        return f"{number_to_words(start)} - {number_to_words(end)}"

    return re.sub(r'(?<!\d)(\d{1,4})\s*[–—-]\s*(\d{1,4})(?!\d)', replace_range, text)


def normalize_decimals(text):
    def replace_decimal(match):
        sign, left, right = match.groups()
        fractional = ' '.join(UNITS[int(digit)] for digit in right)
        words = f"{number_to_words(int(left))} запятая {fractional}"
        return f"минус {words}" if sign else words

    return re.sub(r'(?<![\w.,])(-?)(\d+)[.,](\d+)(?![.,]?\d)', replace_decimal, text)


def normalize_numbers(text):
    text = normalize_decimals(text)
    text = normalize_number_ranges(text)

    def replace_negative(match):
        return f"минус {number_to_words(match.group(1))}"

    text = re.sub(r'(?<![\w\d])-(\d+)(?![\w+])', replace_negative, text)
    return re.sub(r'(?<![\w+])\d+(?![\w+])', lambda match: number_to_words(match.group(0)), text)


def finalize_short_headings(text, max_words=8, max_chars=80):
    lines = text.splitlines()
    result = []

    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            result.append('')
            continue

        needs_period = False
        if stripped[-1] not in '.!?…:;)]}':
            word_count = len(re.findall(r'\w+', stripped, flags=re.UNICODE))
            is_short = word_count <= max_words and len(stripped) <= max_chars
            prev_blank = index == 0 or not lines[index - 1].strip()
            next_blank = index == len(lines) - 1 or not lines[index + 1].strip()
            uppercase_letters = [char for char in stripped if char.isalpha()]
            is_upper_heading = bool(uppercase_letters) and all(char.isupper() for char in uppercase_letters)

            if is_short and (is_upper_heading or (prev_blank and next_blank)):
                needs_period = True

        result.append(f"{stripped}." if needs_period else stripped)

    return '\n'.join(result)


MARKER_RE = re.compile(r'\{(\d+)\}|\[(\d+)\]')


def _format_note(kind, note_text):
    """Оформляет сноску для озвучки с гарантированной точкой на конце."""
    text = note_text.strip()
    if not re.search(r'[.!?…]$', text):
        text += '.'
    prefix = 'Примечание' if kind == 'curly' else 'Справка'
    return f"{prefix}: {text}"


def merge_notes(text, curly_notes, square_notes):
    """Выносит сноски {n}/[n] после конца содержащего их предложения."""
    result = []
    for sentence in sentenize(text):
        pending = []

        def replace_marker(match):
            if match.group(1) is not None:
                note_text = curly_notes.get(match.group(1))
                kind = 'curly'
            else:
                note_text = square_notes.get(match.group(2))
                kind = 'square'
            if note_text is None:
                print(f"⚠ Сноска для маркера {match.group(0)} не найдена — маркер удалён.")
                return ''
            pending.append((kind, note_text))
            return ''

        cleaned = MARKER_RE.sub(replace_marker, sentence.text)
        result.append(cleaned.strip())
        result.extend(_format_note(kind, note) for kind, note in pending)

    return ' '.join(part for part in result if part)


def split_text_chunks(text, max_len=170):
    """Разбивает текст на чанки, не отделяя пунктуацию от слов."""
    break_patterns = [
        r'\s*[,;:]\s*',
        r'\s+(и|а|но|да|же|ли|бы|что|который|где|когда|если|потому|так)\s+',
        r'\s+(в|на|под|над|за|из|с|к|о|об|для|без|через|после|перед|при|между)\s+',
    ]

    def normalize_chunk(chunk):
        chunk = re.sub(r'\s+', ' ', chunk).strip()
        chunk = re.sub(r'\s+([,.;:!?…)\]])', r'\1', chunk)
        # Пробел после запятой/точки с запятой/двоеточия ставим только перед
        # обычным символом: не разрываем повторы пунктуации и десятичные дроби.
        chunk = re.sub(r'([,;:])(?=[^\s)\].,;:!?…\d])', r'\1 ', chunk)
        chunk = re.sub(r'([(\[])\s+', r'\1', chunk)
        chunk = re.sub(r'\s+([)\]])', r'\1', chunk)
        return chunk

    def split_chunk(chunk):
        chunk = normalize_chunk(chunk)
        if len(chunk) <= max_len:
            return [chunk]

        segment = chunk[:max_len]
        for index, pattern in enumerate(break_patterns):
            matches = list(re.finditer(pattern, segment, flags=re.IGNORECASE))
            if not matches:
                continue

            last_match = matches[-1]
            if index == 0:
                split_pos = last_match.end()
                first_part = re.sub(r'[;:]\s*$', ',', chunk[:split_pos].rstrip())
                second_part = chunk[split_pos:]
            else:
                split_pos = last_match.start()
                first_part = chunk[:split_pos]
                second_part = chunk[split_pos:]

            first_part = normalize_chunk(first_part)
            second_part = normalize_chunk(second_part)
            if first_part and second_part:
                return [first_part, *split_chunk(second_part)]

        last_space = chunk.rfind(' ', 0, max_len)
        if last_space > 50:
            first_part = normalize_chunk(chunk[:last_space])
            second_part = normalize_chunk(chunk[last_space:])
            if first_part and second_part:
                return [first_part, *split_chunk(second_part)]

        return [chunk]

    result = []
    for sentence in sentenize(text.strip()):
        sentence_text = sentence.text.strip()
        if sentence_text:
            result.extend(split_chunk(sentence_text))

    return result


def smart_split_long_sentences(text, max_len=170):
    return ' '.join(split_text_chunks(text, max_len=max_len))


def finalize_text_for_tts(text):
    """Финализация текста для TTS после обработки ruaccent."""
    # 1. Преобразуем слова ВЕРХНИМ РЕГИСТРОМ в Заглавные (сохраняя ударения)
    def caps_to_title(match):
        word = match.group(0)
        # Преобразуем только если это действительно верхний регистр (минимум 2 буквы)
        letters = [c for c in word if c.isalpha()]
        if len(letters) >= 2 and all(c.isupper() for c in letters):
            # Преобразуем в заглавный формат, сохраняя знаки ударений
            return word.capitalize()
        return word

    # Ищем слова с ударениями, написанные верхним регистром
    text = re.sub(r'\b[А-ЯЁ][А-ЯЁ+]*\b', caps_to_title, text)

    # 2. Удаляем нечитаемые символы (делаем это ДО работы со скобками)
    # Удаляем: @, «», "", '', *, _, #, ~ и другие нечитаемые символы
    # Оставляем: буквы, цифры, базовую пунктуацию (.!?,;:-) и знаки ударений
    text = re.sub(r'[@*#~_`\u00AB\u00BB\u201C\u201D\u201E\u201F\u2033\u2036]', '', text)

    # 3. Добавляем точку перед скобками и удаляем скобки
    # Обрабатываем вложенные скобки (изнутри наружу), несколько проходов
    for _ in range(5):  # максимум 5 уровней вложенности
        new_text = re.sub(r'\(([^()]*)\)', r'. \1', text)
        if new_text == text:
            break
        text = new_text

    # 4. Убираем лишние пробелы и приводим пунктуацию в порядок
    # Множественные пробелы -> один
    text = re.sub(r'\s{2,}', ' ', text)
    # Пробел перед точкой, запятой и т.д. убираем
    text = re.sub(r'\s+([.,;:!?…)])', r'\1', text)
    # После пунктуации пробел ставим только перед обычным символом, не разрывая
    # комбинированные знаки (?!, !!!, ...) и десятичные дроби.
    text = re.sub(r'([,;:!?…])(?=[^\s)\].,;:!?…\d])', r'\1 ', text)
    # Точка между предложениями: добавляем пробел перед заглавной буквой,
    # не затрагивая сокращения/инициалы вроде «т.д.» и «И.И.».
    text = re.sub(r'(?<=[а-яё0-9])\.(?=[А-ЯЁA-Z])', '. ', text)

    # 5. Чистим двойную пунктуацию, не ломая многоточие.
    # Заменяем ",." или ".," на одну точку
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r'\.\s*,', '.', text)
    # Убираем пробелы в начале и конце
    text = text.strip()

    return text


_ACCENTIZER = None
_ACCENTIZER_INITIALIZED = False


def get_accentizer():
    """Ленивая загрузка RUAccent один раз на процесс."""
    global _ACCENTIZER, _ACCENTIZER_INITIALIZED
    if _ACCENTIZER_INITIALIZED:
        return _ACCENTIZER

    _ACCENTIZER_INITIALIZED = True
    try:
        accentizer = RUAccent()
        accentizer.load(
            omograph_model_size=ACCENT_MODEL,
            use_dictionary=USE_DICT,
            custom_dict=CUSTOM_ACCENTS,
            device='CUDA',
            tiny_mode=False
        )
        _ACCENTIZER = accentizer
    except Exception as e:
        print(f"❌ Ошибка ruaccent: {e}")
        print("⚠ Продолжаем без ударений!")
    return _ACCENTIZER


def prepare_file(input_path, output_path):
    print("📥 Чтение файла...")
    text = read_text_file(input_path)

    print("🧾 Нормализация коротких заголовков...")
    text = finalize_short_headings(text)

    print("🔗 Обработка сносок...")
    curly_ids = {m.group(1) for m in MARKER_RE.finditer(text) if m.group(1) is not None}
    square_ids = {m.group(2) for m in MARKER_RE.finditer(text) if m.group(2) is not None}
    notes_c = load_notes(CURLY_FILE, known_ids=curly_ids)
    square_path = SQUARE_FILE if Path(SQUARE_FILE).exists() else LEGACY_SQUARE_FILE
    notes_s = load_notes(square_path, known_ids=square_ids)
    text = merge_notes(text, notes_c, notes_s)

    print("🔢 Преобразование чисел в текст...")
    text = normalize_numbers(text)

    print("✂️ Умная разбивка длинных предложений...")
    chunks = split_text_chunks(text)
    text = ' '.join(chunks)

    print(f"🗣 Расстановка ударений (модель: {ACCENT_MODEL})...")
    accentizer = get_accentizer()
    if accentizer is not None:
        processed_chunks = []
        for index, chunk in enumerate(chunks, 1):
            if not chunk.strip():
                continue
            try:
                processed_chunks.append(accentizer.process_all(chunk))
            except Exception as chunk_error:
                print(f"❌ Ошибка ruaccent на чанке {index}: {chunk_error}")
                print(f"🧩 Проблемный чанк: {chunk}")
                processed_chunks.append(chunk)
        text = ' '.join(processed_chunks)

    print("✨ Финализация текста для TTS...")
    text = finalize_text_for_tts(text)

    print("💾 Сохранение...")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"✅ Готово! Файл: {output_path}")