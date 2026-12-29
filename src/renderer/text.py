"""Deterministic top overlay with up to four rows, including intentional gaps."""
from pathlib import Path
import unicodedata

from PIL import Image, ImageDraw, ImageFont


def lines_from_text(text):
    lines = unicodedata.normalize('NFC', text).replace('\r\n', '\n').replace('\r', '\n').split('\n')
    lines = [line.strip() for line in lines]
    if not 1 <= len(lines) <= 4 or not any(lines):
        raise ValueError('Пришли от 1 до 4 строк. Пустые строки тоже считаются; хотя бы одна должна содержать текст.')
    if sum(map(len, lines)) > 240 or any(len(line) > 80 for line in lines):
        raise ValueError('Текст слишком длинный. Сократи строки и пришли текст снова.')
    if any(unicodedata.category(c).startswith('C') or unicodedata.category(c) == 'So' for line in lines for c in line):
        raise ValueError('Используй обычный текст без эмодзи и служебных символов.')
    return lines


def font_file():
    path = next((p for p in (
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
        Path('C:/Windows/Fonts/arialbd.ttf'),
    ) if p.is_file()), None)
    if path is None:
        raise RuntimeError('Text font is unavailable')
    return str(path)


def normalize_style(style=None):
    style = dict(style or {})
    result = {'version': 2, 'alignment': style.get('alignment', 'left'),
              'background': style.get('background', 'dark')}
    if style.get('version', 2) != 2 or result['alignment'] not in {'left', 'center', 'right', 'justify'} or result['background'] not in {'dark', 'light', 'white', 'black', 'none'}:
        raise ValueError('Недопустимое оформление текста.')
    return result


def layout(text, style=None):
    lines, style = lines_from_text(text), normalize_style(style)
    stroke = 2 if style['background'] == 'none' else 0
    for size in range(72, 39, -1):
        font = ImageFont.truetype(font_file(), size)
        widths = [max(font.getlength(line), font.getbbox(line)[2] - font.getbbox(line)[0]) + 2 * stroke for line in lines]
        if max(widths) <= 800:
            break
    else:
        raise ValueError('Текст слишком длинный. Сократи строки и пришли текст снова.')
    step, runs, rows = round(size * 1.4), [], []
    for index, (line, width) in enumerate(zip(lines, widths)):
        y, x = 250 + index * step, 104
        alignment = style['alignment']
        if alignment == 'center':
            x += (800 - width) / 2
        elif alignment == 'right':
            x += 800 - width
        words = line.split()
        word_width = sum(font.getlength(word) for word in words)
        gap = (800 - 2 * stroke - word_width) / (len(words) - 1) if len(words) > 1 else 0
        justified = alignment == 'justify' and len(words) > 1 and font.getlength(' ') <= gap <= 2 * font.getlength(' ')
        row_runs = []
        for word in words if justified else [line]:
            bearing = font.getbbox(word, anchor='lt')[0]
            run = {'text': word, 'x': x + stroke - bearing, 'y': y + stroke}
            row_runs.append(run)
            x += font.getlength(word) + gap
        runs.extend(row_runs)
        rows.append({'width': 800 if justified else width, 'x': row_runs[0]['x'] - stroke,
                     'y': y, 'justified': justified})
    bottom = max(run['y'] + font.getbbox(run['text'] or 'Ag', anchor='lt')[3] + stroke for run in runs) + 30
    return {'lines': lines, 'font_size': size, 'position': 'top', 'style': 'top-four-lines-v2',
            'format': style, 'box': [72, 220, 936, bottom], 'rows': rows, 'runs': runs}


def overlay(text, destination, style=None):
    if style is None:
        return legacy_overlay(text, destination)
    info = layout(text, style)
    style = info['format']
    image = Image.new('RGBA', (1080, 1920))
    draw = ImageDraw.Draw(image)
    fills = {'dark': (0, 0, 0, 190), 'light': (0, 0, 0, 102),
             'white': (255, 255, 255, 255), 'black': (0, 0, 0, 255)}
    if style['background'] != 'none':
        draw.rounded_rectangle(info['box'], radius=16, fill=fills[style['background']])
    font = ImageFont.truetype(font_file(), info['font_size'])
    for run in info['runs']:
        draw.text((run['x'], run['y']), run['text'], font=font, anchor='lt',
                  fill='black' if style['background'] == 'white' else 'white',
                  stroke_width=2 if style['background'] == 'none' else 0, stroke_fill='black')
    image.save(destination)
    return info


def legacy_overlay(text, destination):
    lines = lines_from_text(text)
    font_path = next((path for path in (
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
        Path('C:/Windows/Fonts/arialbd.ttf'),
    ) if path.is_file()), None)
    if font_path is None:
        raise RuntimeError('Text font is unavailable')
    for size in range(64, 39, -1):
        font = ImageFont.truetype(str(font_path), size)
        if all(font.getlength(line) <= 800 for line in lines):
            break
    else:
        raise ValueError('Текст слишком длинный. Сократи строки и пришли текст снова.')
    image = Image.new('RGBA', (1080, 1920))
    draw = ImageDraw.Draw(image)
    step = round(size * 1.4)
    draw.rounded_rectangle((72, 220, 936, 280 + len(lines) * step), radius=16, fill=(0, 0, 0, 190))
    for index, line in enumerate(lines):
        draw.text((104, 250 + index * step), line, font=font, fill='white', anchor='lt')
    image.save(destination)
    return {'lines': lines, 'position': 'top', 'font_size': size, 'style': 'top-four-lines-v1'}
