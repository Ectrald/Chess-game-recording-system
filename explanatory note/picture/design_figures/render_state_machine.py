from pathlib import Path
import html
import cairosvg
ROOT=Path(__file__).resolve().parents[2]
FIG=ROOT/'picture'/'design_figures'
W,H=2300,1400
S=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
   '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L10 5L0 10Z" fill="#222"/></marker></defs>',
   f'<rect width="{W}" height="{H}" fill="white"/>']
def txt(text,x,y,size=26,anchor='middle',bold=False):
    lines=text.split('\n')
    out=[f'<text x="{x}" y="{y}" font-family="DejaVu Sans" font-size="{size}" font-weight="{"bold" if bold else "normal"}" fill="#111" text-anchor="{anchor}">']
    for i,line in enumerate(lines): out.append(f'<tspan x="{x}" dy="{0 if i==0 else size*1.22}">{html.escape(line)}</tspan>')
    out.append('</text>')
    return ''.join(out)
def node(x,y,title,desc,w=300,h=130):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="24" fill="white" stroke="#222" stroke-width="3.2"/>'
            +txt(title,x+w/2,y+49,30,bold=True)+txt(desc,x+w/2,y+91,25))
def path(points,dash=False,arrow=True,width=3.0):
    d='M '+' L '.join(f'{x} {y}' for x,y in points)
    ds=' stroke-dasharray="12 9"' if dash else ''
    end=' marker-end="url(#arr)"' if arrow else ''
    return f'<path d="{d}" fill="none" stroke="#222" stroke-width="{width}"{ds}{end}/>'
def tag(label,x,y,size=23,anchor='middle'):
    lines=label.split('\n'); mw=max(len(z) for z in lines)*size*.54+24; hh=len(lines)*size*1.2+12
    x0=x-mw/2 if anchor=='middle' else x if anchor=='start' else x-mw
    return f'<rect x="{x0}" y="{y-size+1}" width="{mw}" height="{hh}" fill="white" opacity=".98"/>'+txt(label,x,y,size,anchor)

# Active-session composite state: main flow on the upper row, recovery on lower rows.
S.append('<rect x="300" y="135" width="1680" height="1150" rx="34" fill="none" stroke="#555" stroke-width="3.4"/>')
S.append('<rect x="330" y="108" width="380" height="55" fill="white"/>')
S.append(txt('Активный сеанс',345,147,35,'start',True))
# Main lifecycle row.
S += [path([(700,365),(760,365)]), tag('доска найдена',730,270,19),
      path([(1060,365),(1120,365)]), tag('геометрия верна',1090,270,19),
      path([(1420,365),(1480,365)]), tag('движение',1450,270,19)]
# Movement settles, then is verified from right to left on the second row.
S += [path([(1630,430),(1630,700)]), tag('завершено',1810,570,19,'start'),
      path([(1480,765),(1420,765)]), tag('кадры стабильны',1450,665,18)]
# Accepted move returns from VERIFYING to STABLE.
S += [path([(1270,700),(1270,430)]), tag('ход принят',1310,555,19,'start')]
# Verification can be uncertain; additional observations/operator choice trigger re-check.
S += [path([(1270,830),(1270,990)]),
      path([(1270,1120),(1270,1200),(1930,1200),(1930,875),(1270,875),(1270,830)],dash=True),
      tag('повторная оценка',1610,908,18)]
# Timeout in localization and a retry path.
S += [path([(550,430),(550,700)]), tag('тайм-аут',600,565,19,'start'),
      path([(400,765),(350,765),(350,365),(400,365)],dash=True)]
# Calibration error returns to localization using a distinct upper route.
S += [path([(910,300),(910,220),(550,220),(550,300)],dash=True),
      tag('ошибка калибровки',730,210,18)]
# Stable observation may be paused or lost; use separate, non-crossing routes.
S += [path([(1360,430),(1360,520),(910,520),(910,700)]), tag('пауза',1115,500,19),
      path([(1220,430),(1220,620),(550,620),(550,700)]), tag('потеря доски',850,600,18)]
# Resume from pause: route below the recovery states, then return to board location.
S += [path([(1060,765),(1100,865),(330,865),(330,365),(400,365)],dash=True),
      tag('возобновление и повторная проверка',740,895,17)]
# Start marker, IDLE state, external STOPPED final state.
S += ['<circle cx="145" cy="245" r="15" fill="#222"/>', path([(145,260),(145,300)]), node(35,300,'IDLE','ожидание',220,130),
      path([(255,365),(400,365)]), tag('запуск',330,335,19),
      path([(1980,365),(2085,365)]), tag('остановка сеанса',2035,270,18),
      '<circle cx="2160" cy="365" r="42" fill="white" stroke="#222" stroke-width="3.2"/><circle cx="2160" cy="365" r="31" fill="white" stroke="#222" stroke-width="2.6"/>',
      txt('STOPPED',2160,440,27,bold=True)]
# Nodes are drawn last so connector lines never obscure their boundaries or labels.
S += [node(400,300,'LOCATING_BOARD','поиск доски'),node(760,300,'CALIBRATING','калибровка'),node(1120,300,'STABLE','устойчивая позиция'),node(1480,300,'MOVING','движение фигуры'),
      node(400,700,'BOARD_LOST','доска потеряна'),node(760,700,'PAUSED','пауза'),node(1120,700,'VERIFYING','проверка перехода'),node(1480,700,'SETTLING','стабилизация'),node(1120,990,'UNCERTAIN','неоднозначность')]
S.append('</svg>')
svg=''.join(S).encode('utf-8')
(FIG/'state_machine.svg').write_bytes(svg)
cairosvg.svg2pdf(bytestring=svg,write_to=str(FIG/'state_machine.pdf'))
cairosvg.svg2png(bytestring=svg,write_to=str(FIG/'state_machine.png'),output_width=2300,output_height=1400)
