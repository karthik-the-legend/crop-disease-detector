"""Coverage matrix of the 178 reference pictures of version 3.1.

    python docs/redesign-4.0/coverage.py <before.zip> <folder with the new pictures>   ->  COVERAGE.md

"Retaken" is only written when the new picture really exists on disk.
"""
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
before = sorted(i.filename for i in zipfile.ZipFile(sys.argv[1]).infolist() if not i.is_dir())
after = Path(sys.argv[2])

# number: route, component, state, before, now, tests (names of the groups in app/e2e/run.mjs)
APP = {
    '01-choose-language': ('#/ (first start)', 'Welcome', 'no language chosen', 'Plain list of five languages', 'Native names, a listen button for each, larger rows; the phone language comes chosen', 'phone, theme'),
    '02-hello': ('#/ (first start)', 'Welcome', 'language chosen', 'Picture with a short text', 'Three facts, a crop plant, one clear action', 'phone, theme'),
    '03-home-first-time': ('#/', 'Home', 'no checks yet', 'Generic plant and photo tips', 'Crop choice and Take photo in one card, call card, shortcuts, photo tips', 'languages, a11y, dark'),
    '04-home': ('#/', 'Home', 'with checks', 'Reminder and two last checks', 'Plant of the crop used last, due plant, open tasks, call card, latest checks, saved weather only when under 3 hours old', 'leaves, a11y, dark, sizes'),
    '05-choose-crop': ('#/check', 'Scan', 'nothing chosen', 'Emoji pictures', 'Drawn plant for each of the 13 crops, search, crops used last', 'phone, a11y, dark, sizes'),
    '05b-choose-crop-cotton': ('#/check', 'Scan', 'crop chosen', 'Tick on the card', 'Same choice with outline, tick and the crop named beside the camera button', 'phone, languages'),
    '07-photo-tips': ('#/check', 'TipsSheet', 'before the first photo', 'Four example photos', 'Kept, larger, opens the live camera', 'leaves, a11y, dark'),
    '08-fit-the-leaf': ('#/check', 'Cropper', 'photo opened', 'Zoom by buttons', 'Light, leaf and sharpness told at once, slider, pinch and drag, all controls in view', 'flow (5 languages), faults, a11y, dark'),
    '10-photo-refused': ('#/check', 'Cropper', 'photo too dark', 'Reason and two buttons', 'The reason is told before and after the check; take again, or check anyway (never a strong match)', 'bad, faults'),
    '11-result-sick': ('#/result/:id', 'Result', 'strong match', 'Long page', 'Own photo beside a real example, name, urgency, match, listen, compare and the first step on the first screen; comparison viewer with shared zoom', 'flow (5 languages), results, a11y, dark, model'),
    '11b-result-leaf-curl': ('#/result/:id', 'Result', 'strong match', 'Long page', 'As above', 'phone, languages'),
    '11c-result-steps': ('#/result/:id', 'Steps', 'steps in view', 'Plain checklist', 'Numbered cards with a large tick box; the advice text is unchanged', 'phone'),
    '11d-result-early-blight': ('#/result/:id', 'Result', 'strong match', 'Long page', 'As above', 'phone'),
    '16-many-photos': ('#/check', 'Many', 'finished', 'Counts for each problem', 'Photos can be reviewed first; counts, failures listed on their own', 'many'),
    '17-my-checks': ('#/history', 'History', 'with checks', 'List with delete', 'Search, period and crop filters, bars, delete asks first and can be undone', 'phone, a11y, dark'),
    '18-my-checks-empty': ('#/history', 'History', 'empty', 'Short text', 'What it is for, and one action', 'phone'),
    '19-one-plant': ('#/plant/:id', 'Plant', 'two checks', 'Timeline', 'Own label, first and latest side by side, timeline, days until the next look', 'leaves, a11y, dark'),
    '20-do-now-empty': ('#/plan', 'Plan', 'empty', 'Short text', 'What it is for, and one action', 'a11y'),
    '21-do-now': ('#/plan', 'Plan', 'open tasks', 'All steps in one list', 'Steps for each plant with progress', 'leaves, a11y, dark'),
    '22-weather-choose-place': ('#/weather', 'Weather', 'no place', 'Town box and location button', 'Kept, larger, with the privacy line', 'weather, a11y, dark'),
    '23-weather': ('#/weather', 'Weather', 'forecast', 'Slider of hours', 'Conditions now, hour cards for two days; the good-hour rule is unchanged', 'weather'),
    '25-guide': ('#/guide', 'Guide', 'all crops', 'List by crop', 'Search, crop filter, photo grid', 'desktop, a11y, dark'),
    '27-guide-disease': ('#/guide/:id', 'GuidePage', 'one disease', 'Photo and text', 'Larger photo that can be enlarged, symptoms, steps, call card; text unchanged', 'languages, a11y, dark'),
    '27b-guide-rice-blast': ('#/guide/:id', 'GuidePage', 'one disease', 'Photo and text', 'As above', 'languages, a11y'),
    '28-settings': ('#/settings', 'Settings', '', 'Language, theme, about', 'Language, look, larger text, less movement, voice speed, storage, about', 'theme, a11y, dark'),
}
COMPUTER = {
    '01-home': ('#/', 'Home', 'with checks', 'Narrow column in an empty window', 'Side bar with eight places, 12-column home', 'desktop, sizes'),
    '02-choose-crop': ('#/check', 'Scan', '', 'Narrow column', 'Crop grid with the chosen crop and photo buttons beside it', 'desktop, sizes'),
    '03-result': ('#/result/:id', 'Result', 'strong match', 'One long column', 'Photo on the left, answer and steps on the right', 'desktop'),
    '04-guide': ('#/guide', 'Guide', '', 'Narrow list', 'Photo grid', 'desktop, sizes'),
    '05-settings': ('#/settings', 'Settings', '', 'Picture was blurred: taken while the screen change still ran', 'No blur in screen changes any more; two columns', 'desktop, sizes'),
}
SITE = {
    '1-home': ('/', 'home', 'Headline, phone picture, links', 'New headline, plant that can be turned, real result screen, crops that open the app'),
    '2-how-to-use': ('/how/', 'how', 'Four pictures in a row', 'Steps that show their own real screen, photo comparison, limits'),
    '3-crops': ('/crops/', 'crops', 'List with emoji', 'Search, disease list and count for each crop, how it was tested, check this crop'),
    '4-accuracy': ('/accuracy/', 'accuracy', 'Bars and table', 'Counts beside every percentage, source, model version, three plain questions; same figures'),
    '5-get-help': ('/help/', 'help', 'Phone number and KVK', 'Same verified contacts, plus what to have ready before calling'),
    '6-get-the-app': ('/get/', 'get', 'Browser and Android', 'Same two ways, plus which permissions the app asks for'),
    '7-language-menu': ('/', 'template', 'Menu', 'Larger rows; stays on the same page'),
}

rows, missing = [], []
for name in before:
    p = name.split('/')
    base = p[-1][:-4]
    full = base.endswith('-full-length')
    key = base.removesuffix('-full-length')
    if p[1] == 'overview':
        info = ('overview', '-', '-', '-', '-', 'sheet of many screens', 'Sheet made from the pictures below', 'New sheets in this folder', '-')
        new = None
    elif p[1] == 'app':
        lang, theme = p[2].split('-')
        wide = theme == 'computer'
        route, comp, state, was, now, tests = (COMPUTER if wide else APP)[key]
        info = ('app, 1440 px' if wide else 'app, phone', lang, 'light' if wide else theme, route, comp, state + (', whole page' if full else ''), was, now, tests)
        new = after / 'app' / p[2] / p[3]
        if full and not new.exists():      # the new screen fits without scrolling
            new = after / 'app' / p[2] / f'{key}.png'
    else:
        route, comp, was, now = SITE[key]
        lang = p[3]
        code = {'English': '', 'Hindi': '/hi', 'Tamil': '/ta', 'Telugu': '/te', 'Kannada': '/kn'}[lang]
        info = (f"website, {'390' if p[2] == 'phone' else '1440'} px", lang, 'light', code + route, f'site/pages/{comp}.html', 'menu open' if key.startswith('7') else ('whole page' if full else ''), was, now, 'site: layout, use')
        new = after / 'website' / p[2] / lang / p[4]
    done = 'see sheets' if new is None else 'retaken' if new.exists() else 'NOT RETAKEN'
    if done == 'NOT RETAKEN':
        missing.append(name)
    rows.append((name.removeprefix('screens-3.1/'), *info, 'done', done))

head = ('Reference picture', 'Platform', 'Language', 'Theme', 'Route', 'Component', 'State', 'Before (3.1)', 'Now (4.0)', 'Test groups', 'Built', 'New picture')
text = f"""# Coverage matrix: {len(rows)} reference pictures

Made by `coverage.py`. "Retaken" means that the same screen was opened again in version 4.0 and saved under the same name
(`node e2e/pictures.mjs`). Test groups are in `app/e2e/run.mjs` and `app/e2e/site.mjs`; their results are in [REPORT.md](REPORT.md).
Everything was tested in a desktop browser (Edge), not on a phone.

| {' | '.join(head)} |
|{'---|' * len(head)}
""" + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows) + '\n'
(HERE / 'COVERAGE.md').write_text(text, encoding='utf-8', newline='\n')
print(len(rows), 'rows,', len(missing), 'not retaken'); print('\n'.join(missing))
