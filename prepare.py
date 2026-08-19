import re

from razdel import sentenize
from ruaccent import RUAccent

# ================= НАСТРОЙКИ =================
# Модель ruaccent: 'tiny' (быстро, ~512МБ ОЗУ) или 'turbo3.1' (качественнее, ~2ГБ ОЗУ)
ACCENT_MODEL = 'turbo3.1'
USE_DICT = True  # Использовать словарь для точности

# Словарь замен для специфических слов (формат: {'слово': 'сл+ово'})
CUSTOM_ACCENTS = {
    # Пример: {'замок': 'з+амок'}  # если контекст требует
    'Мэриан': 'М+эриан',
    'Уиггинс': 'У+иггинс',
    'Джабраил': 'Джабра+ил',
    'Фаришта': 'Фар+ишта',
    'Саладин': 'Салад+ин',
    'Чамча': 'Чамч+а'
}
CURLY_FILE='input/notes/notes_curly.txt'  # Сноски вида {1}
SQUARE_FILE= 'temp/notes_square.txt'  # Примечания вида [1]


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
)


def load_notes(path):
    """Парсит файл сносок: номер на строке -> текст"""
    notes = {}
    current_id = None
    current_text = []

    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                stripped = line.strip()
                if stripped.isdigit():
                    if current_id and current_text:
                        clean = re.sub(r'\s+', ' ', ' '.join(current_text))
                        notes[current_id] = clean
                    current_id = stripped
                    current_text = []
                elif stripped and current_id:
                    current_text.append(stripped)
            # Последняя запись
            if current_id and current_text:
                clean = re.sub(r'\s+', ' ', ' '.join(current_text))
                notes[current_id] = clean
    except FileNotFoundError:
        print(f"⚠ Файл {path} не найден")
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

    words = []
    chunks = []
    while number:
        chunks.append(number % 1000)
        number //= 1000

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


def normalize_numbers(text):
    text = normalize_number_ranges(text)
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
                return match.group(0)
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
        chunk = re.sub(r'\s+([,.!?;:])', r'\1', chunk)
        chunk = re.sub(r'([,;:])(?=[^\s)\]])', r'\1 ', chunk)
        chunk = re.sub(r'([!?])(?=[^\s)\]])', r'\1 ', chunk)
        chunk = re.sub(r'\.(?=[^\s.\)\]])', '. ', chunk)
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

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result = []
    for sentence in sentences:
        if sentence.strip():
            result.extend(split_chunk(sentence))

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
    text = re.sub(r'\s+([.,;:!?)])', r'\1', text)
    # После точки/запятой и т.д. должен быть пробел (если его нет и это не конец строки)
    text = re.sub(r'([.,;:!?)])([^\s\)])', r'\1 \2', text)

    # 5. Чистим двойную пунктуацию: ",." -> ".", ". ." -> "." и т.п.
    # Заменяем ",." или ".," на одну точку
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r'\.\s*,', '.', text)
    # Двойные точки -> одна
    text = re.sub(r'\.\s*\.', '.', text)
    # Убираем пробелы в начале и конце
    text = text.strip()

    return text


def prepare_file(input_path, output_path):
    print("📥 Чтение файла...")
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print("🧾 Нормализация коротких заголовков...")
    text = finalize_short_headings(text)

    print("🔗 Обработка сносок...")
    notes_c = load_notes(CURLY_FILE)
    notes_s = load_notes(SQUARE_FILE)
    text = merge_notes(text, notes_c, notes_s)

    print("🔢 Преобразование чисел в текст...")
    text = normalize_numbers(text)

    print("✂️ Умная разбивка длинных предложений...")
    chunks = split_text_chunks(text)
    text = ' '.join(chunks)

    print(f"🗣 Расстановка ударений (модель: {ACCENT_MODEL})...")
    try:
        accentizer = RUAccent()
        accentizer.load(
            omograph_model_size=ACCENT_MODEL,
            use_dictionary=USE_DICT,
            custom_dict=CUSTOM_ACCENTS,
            device='CUDA',
            tiny_mode=False
        )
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
    except Exception as e:
        print(f"❌ Ошибка ruaccent: {e}")
        print("⚠ Продолжаем без ударений!")

    print("✨ Финализация текста для TTS...")
    text = finalize_text_for_tts(text)

    print("💾 Сохранение...")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

    print(f"✅ Готово! Файл: {output_path}")