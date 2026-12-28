"""Package the verified browser replay for offline use. No server or extra packages needed."""
from base64 import b64encode
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE / "viewer" / "dist"


def asset(filename, content_type):
    data = b64encode((DIST / filename).read_bytes()).decode('ascii')
    return 'data:' + content_type + ';base64,' + data


def read(filename):
    return (DIST / filename).read_text(encoding='utf-8')


def build():
    data = read('runs.json')
    parsed = json.loads(data)
    if len(parsed['runs']) != 19 or sum(len(r['windows']) for r in parsed['runs']) != 4012:
        raise ValueError('Check replay coverage before packaging.')
    html = read('index.html').replace('logo.svg', asset('logo.svg', 'image/svg+xml'))
    css = read('style.css').replace('url(inter.woff2)', 'url('+asset('inter.woff2', 'font/woff2')+')')
    html = html.replace('<link rel="stylesheet" href="style.css">', '<style>'+css+'</style>')
    html = html.replace('<link rel="stylesheet" href="diagnosis.css">', '<style>'+read('diagnosis.css')+'</style>')
    for name in ('icons.js', 'app.js', 'diagnosis.js', 'actions.js'):
        js = read(name).replace('chiller.png', asset('chiller.png', 'image/png'))
        if name == 'icons.js':
            js = 'window.recordedRuns=' + data.replace('<', '\\u003c') + ';\n' + js
        html = html.replace('<script src="'+name+'"></script>', '<script>'+js+'</script>')
    for file in ('inter-license.txt','lucide-license.txt'):
        html = html.replace('</body>', '<!--\n'+read(file).replace('--','- -')+'\n-->\n</body>')
    output = HERE / 'ChillerScope.html'
    if any(s in html for s in ('<script src=', 'src="chiller.png"','href="style.css"','url(inter.woff2)')):
        raise ValueError('Unresolved local dependency.')
    output.write_text(html, encoding='utf-8')
    print(output, output.stat().st_size)


if __name__ == '__main__':
    build()
