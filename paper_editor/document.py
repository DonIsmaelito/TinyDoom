"""Match the draft's editable LaTeX passages to lines in its typeset PDF."""
import collections
import difflib
import re
import unicodedata
import xml.etree.ElementTree as ET


def group(text, start):
    """Read a balanced TeX argument, including nested math and formatting."""
    depth = 1
    for end in range(start + 1, len(text)):
        if text[end] in '{}' and text[end-1] != '\\':
            depth += 1 if text[end] == '{' else -1
            if not depth:
                return text[start+1:end], end+1
    return None, start


def tokens(text):
    """Keep formatted fragments lossless while exposing ordinary prose for typing."""
    result = []
    pattern = re.compile(r'\$[^$]*\$|\\(?:[a-zA-Z]+\*?|.)|~')
    pos = 0
    while match := pattern.search(text, pos):
        if match.start() > pos:
            result.append({'text': text[pos:match.start()]})
        raw = match.group()
        end = match.end()
        args = []
        while end < len(text) and text[end] == '{':
            value, next_pos = group(text, end)
            if value is None:
                break
            args.append(value)
            end = next_pos
        label = args[-1] if args else raw
        if raw.startswith(r'\cite'):
            label = '[' + ', '.join(args) + ']'
        elif raw in (r'\ref', r'\pageref'):
            label = '[' + label + ']'
        elif raw == '~':
            label = ' '
        elif raw == r'\\':
            label = ' / '
        elif raw.startswith('$'):
            label = raw[1:-1]
        elif len(raw) == 2 and raw[0] == '\\':
            label = raw[1]
        result.append({'text': label, 'raw': text[match.start():end]})
        pos = end
    if pos < len(text):
        result.append({'text': text[pos:]})
    return result


def passages(source):
    blocks = []
    structural = re.compile(r'^\\(?:begin|end|clearpage|newpage|centering|maketitle|bibliography|renewcommand)\b')
    wrapped = re.compile(r'^\\(title|author|section\*?|caption|authorprompt)\{')
    offset = 0
    body = table = False
    pending = None
    for line in source.splitlines(keepends=True):
        raw = line.strip()
        start = offset + len(line) - len(line.lstrip())
        offset += len(line)
        if raw.startswith(r'\begin{document}'):
            body = True
        if raw.startswith(r'\begin{tabular}'):
            table = True
        if raw.startswith(r'\end{tabular}'):
            table = False
        match = wrapped.match(raw)
        if match and (body or match[1] in ('title', 'author')):
            value, end = group(raw, match.end()-1)
            if value and value != 'References':
                blocks.append((start+match.end(), start+end-1, match[1]))
            pending = None
        elif (not body or not raw or structural.match(raw) or table
              or raw.startswith(('%', '{', r'\label'))):
            pending = None
        elif pending is None:
            pending = len(blocks)
            blocks.append((start, start+len(raw), 'prose'))
        else:
            blocks[pending] = (blocks[pending][0], start+len(raw), 'prose')
    return [dict(start=a, end=b, kind=k, parts=tokens(source[a:b])) for a,b,k in blocks]


def words(text):
    return re.findall(r'[^\W_]+', unicodedata.normalize('NFKD', text).casefold())


def map_pages(xml, blocks):
    ns = '{http://www.w3.org/1999/xhtml}'
    doc = ET.fromstring(xml)
    pages, lines, pdf_words, line_of_word = [], [], [], []
    for p, node in enumerate(doc.iter(ns+'page')):
        pages.append(dict(width=float(node.get('width')), height=float(node.get('height')), regions=[]))
        for line in node.iter(ns+'line'):
            content = ' '.join(w.text or '' for w in line.findall(ns+'word'))
            split = words(content)
            line_of_word.extend([len(lines)] * len(split))
            pdf_words.extend(split)
            lines.append((p, [float(line.get(key)) for key in ('xMin','yMin','xMax','yMax')]))
    src_words, block_of_word = [], []
    for i, b in enumerate(blocks):
        split = words(''.join(part['text'] for part in b['parts']))
        src_words.extend(split)
        block_of_word.extend([i] * len(split))
    votes = collections.defaultdict(collections.Counter)
    for a,b,n in difflib.SequenceMatcher(None, src_words, pdf_words, autojunk=False).get_matching_blocks():
        if n >= 2:
            for i in range(n):
                votes[line_of_word[b+i]][block_of_word[a+i]] += 1
    # Group nearby lines from the same passage. A passage may cross a page.
    for l, (page, box) in enumerate(lines):
        if not votes[l]:
            continue
        owner, count = votes[l].most_common(1)[0]
        if count < 2 and len(words(''.join(t['text'] for t in blocks[owner]['parts']))) > 1:
            # Keep single-word final lines when the preceding line is part of the passage.
            if not votes.get(l-1, {}).get(owner):
                continue
        regions = pages[page]['regions']
        prior = regions[-1] if regions else None
        if prior and prior['id'] == owner and abs(box[1]-prior['box'][3]) < 7:
            x,y,r,d = prior['box']
            prior['box'] = [min(x,box[0]), min(y,box[1]), max(r,box[2]), max(d,box[3])]
        else:
            regions.append(dict(id=owner,box=box))
    return pages
