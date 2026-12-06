"""
theme.py — the single source of the site's design.

Palette "Meridian: Sky & Ink".  Every colour is a CSS custom property, defined
once for light and once for dark; components are styled through the tokens only,
so re-theming means editing PALETTE and nothing else.

All contrast pairs were verified against WCAG 2.x: body text >= 12:1,
muted / link / emphasis >= 4.5:1, in both themes.

The emphasis colour (cold carmine) is deliberately rationed.  It is allowed on:
  - the marker on the active navigation item
  - the status of a position on the Jobs page ("Coming soon", ...)
It must never colour links, headings, body text, buttons or figures.

One type family throughout (the system sans); no uppercase labels.

Layout
  sidebar     >= 900 px wide AND >= 560 px tall: photo, name, navigation and
              profile links in a sticky column; the page is centred and the
              sidebar tint runs to the left edge.  On short screens the column
              is compacted so that every link stays visible.
  otherwise   compact header + a sticky, horizontally scrolling tab strip;
              profile links move to the footer.  (Phones in landscape use this too.)
"""

PALETTE = {
    "light": {
        "bg": "#FBFCFD", "side": "#D8E5F0", "fg": "#10243A", "muted": "#46596E",
        "rule": "#C7D5E2", "accent": "#1D5A88", "accent_strong": "#123F63",
        "em": "#9B2242", "figmat": "#FFFFFF", "soft": "#EEF3F8",
    },
    "dark": {
        "bg": "#0F1A24", "side": "#182633", "fg": "#DCE6EF", "muted": "#9AACBD",
        "rule": "#2A3C4E", "accent": "#7FB4DA", "accent_strong": "#A6CDEA",
        "em": "#E0899A", "figmat": "#E6ECF2", "soft": "#15222E",
    },
}

WIDE = "(min-width:900px) and (min-height:560px)"


def _tokens(d: dict) -> str:
    return (f"--bg:{d['bg']};--side:{d['side']};--fg:{d['fg']};--muted:{d['muted']};"
            f"--rule:{d['rule']};--accent:{d['accent']};--accent-strong:{d['accent_strong']};"
            f"--em:{d['em']};--figmat:{d['figmat']};--soft:{d['soft']}")


_BODY = """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;text-size-adjust:100%;scroll-padding-top:4rem}
@media (min-width:1500px){html{font-size:17px}}
body{margin:0;background:var(--bg);color:var(--fg);
  font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  font-size:1rem;line-height:1.6;-webkit-font-smoothing:antialiased;font-variant-numeric:tabular-nums}
a{color:var(--accent);text-decoration:none;text-underline-offset:.16em}
a:hover{text-decoration:underline}
:focus-visible{outline:2px solid var(--accent-strong);outline-offset:2px;border-radius:2px}
img{max-width:100%;height:auto;display:block}
p{margin:0}
.vh{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}

/* ------------------------------------------------------------ shell */
.shell{max-width:1240px;margin:0 auto}
main{background:var(--bg);min-width:0;padding:1.4rem 1rem 2.5rem}
.wrap{max-width:820px}
aside.side{display:none}

@media WIDE{
  body{background:linear-gradient(90deg,var(--side) 50%,var(--bg) 50%)}
  .shell{display:grid;grid-template-columns:clamp(250px,23vw,290px) minmax(0,1fr);min-height:100vh}
  aside.side{display:flex;flex-direction:column;gap:1.1rem;background:var(--side);
    border-right:1px solid var(--rule);position:sticky;top:env(safe-area-inset-top,0px);height:100vh;overflow-y:auto;
    padding:2rem clamp(1.2rem,1.8vw,1.6rem) 1.5rem}
  main{padding:2.6rem clamp(1.8rem,4vw,3.4rem) 3rem}
}
/* short laptop / landscape-tablet screens: keep every link in view */
@media WIDE and (max-height:880px){
  aside.side{gap:.85rem;padding-top:1.5rem}
  aside.side .photo{width:96px}
  nav.nav a{padding-top:.24rem;padding-bottom:.24rem}
}
@media WIDE and (max-height:720px){ aside.side .who .a{display:none} }

/* ------------------------------------------------------------ sidebar */
.photo{width:128px;aspect-ratio:1;border-radius:6px;object-fit:cover;
  border:1px solid var(--rule);background:var(--figmat)}
.who .name{font-size:clamp(1.3rem,1.5vw,1.42rem);font-weight:650;letter-spacing:-.01em;line-height:1.15;
  margin:0 0 .35rem;color:var(--fg)}
.who .name a{color:inherit}
.who .name a:hover{text-decoration:none}
.who .t{font-size:.93rem;text-wrap:balance}
.who .g{font-size:.93rem;font-weight:600;margin-top:.5rem;line-height:1.35;text-wrap:balance}
.who .a{font-size:.84rem;color:var(--muted);margin-top:.35rem;line-height:1.45}
nav.nav{display:flex;flex-direction:column;border-top:1px solid var(--rule);padding-top:.7rem}
nav.nav a{color:var(--fg);font-size:.95rem;padding:.3rem 0 .3rem .7rem;border-left:2px solid transparent}
nav.nav a:hover{color:var(--accent);text-decoration:none}
nav.nav a[aria-current="page"]{border-left-color:var(--em);font-weight:600}
.ext{font-size:.78em;color:var(--muted);margin-left:.25em}
.links{display:flex;flex-wrap:wrap;gap:.1rem .9rem;margin-top:auto;border-top:1px solid var(--rule);padding-top:.7rem}
.links a{font-size:.84rem;color:var(--muted)}
.links a:hover{color:var(--accent)}

/* ------------------------------------------------------------ phone header + tabs */
.mtop{display:flex;gap:.9rem;align-items:center;background:var(--side);padding:1rem 1rem .9rem}
.mtop .photo{width:64px;border-radius:5px}
.mtop .name{font-size:1.2rem;margin-bottom:.1rem}
.mtop .t,.mtop .g{font-size:.84rem;margin:0;line-height:1.35}
.mnav{position:sticky;top:env(safe-area-inset-top,0px);z-index:10;background:var(--side);border-bottom:1px solid var(--rule)}
.mnav .strip{display:flex;overflow-x:auto;scrollbar-width:none;-webkit-overflow-scrolling:touch;
  padding:0 .5rem;scroll-padding-inline:.5rem;scroll-snap-type:x proximity}
.mnav .strip::-webkit-scrollbar{display:none}
.mnav a{flex:0 0 auto;color:var(--fg);font-size:.92rem;padding:.62rem .5rem .55rem;
  border-bottom:2px solid transparent;scroll-snap-align:start;white-space:nowrap}
.mnav a[aria-current="page"]{border-bottom-color:var(--em);font-weight:600}
.mnav a:hover{text-decoration:none;color:var(--accent)}
.mnav .ext{display:none}
.mnav::after{content:"";position:absolute;right:0;top:0;bottom:1px;width:1.4rem;pointer-events:none;
  background:linear-gradient(90deg,transparent,var(--side))}

/* ------------------------------------------------------------ headings */
h1.page{font-size:1.65rem;font-weight:650;letter-spacing:-.01em;line-height:1.2;margin:0 0 .6rem}
.lede{color:var(--muted);font-size:.98rem;margin:0 0 1.4rem;max-width:44rem}
h2.sec{font-size:1.3rem;font-weight:650;letter-spacing:-.005em;line-height:1.25;color:var(--fg);margin:2.4rem 0 .7rem}
h2.sec:first-child{margin-top:0}

/* ------------------------------------------------------------ home */
.intro{font-size:1.02rem;max-width:44rem}
.intro p+p{margin-top:.8rem}

.cats{border-bottom:1px solid var(--rule)}
details.cat{border-top:1px solid var(--rule)}
details.cat>summary{list-style:none;cursor:pointer;display:grid;grid-template-columns:minmax(0,1fr);
  column-gap:1.4rem;padding:1.1rem 0}
details.cat>summary::-webkit-details-marker{display:none}
.hero,.hero .cap,.cat .cd,.cat .cm{display:block}
.hero{margin-bottom:.8rem}
.hero img{width:100%;aspect-ratio:4/3;object-fit:cover;border:1px solid var(--rule);border-radius:3px;background:var(--figmat)}
.hero .cap{font-size:.78rem;color:var(--muted);line-height:1.4;margin-top:.35rem}
details.cat h3,.topic h3{font-size:1.1rem;font-weight:650;line-height:1.3;margin:0 0 .35rem}
details.cat>summary:hover h3,details.cat[open]>summary h3{color:var(--accent)}
.cat .cd,.topic p{font-size:.95rem;line-height:1.5}
.cat .cm{margin-top:.6rem;font-size:.87rem;color:var(--accent)}
.cat .cm .n{color:var(--muted);margin-right:.6rem}
.cat .cm .open::after{content:" \\25BE"}
details.cat[open] .cm .open::after{content:" \\25B4"}
@media (min-width:600px){
  details.cat>summary{grid-template-columns:minmax(0,40%) minmax(0,1fr);grid-template-rows:auto auto 1fr;align-items:start}
  .hero{grid-row:1/span 3;margin:0}
  details.cat>summary>h3,.cat .cd,.cat .cm{grid-column:2}
  .topic{grid-template-columns:minmax(0,40%) minmax(0,1fr);gap:1.4rem;align-items:start}
}
@media (min-width:1100px){
  details.cat>summary,.topic{grid-template-columns:300px minmax(0,1fr)}
}

.plist{list-style:none;margin:0 0 1.2rem;padding:0}
.plist li{display:grid;grid-template-columns:150px minmax(0,1fr);gap:1.1rem;padding:.9rem 0;border-top:1px dotted var(--rule)}
.pth{width:100%;aspect-ratio:4/3;object-fit:contain;background:var(--figmat);border:1px solid var(--rule);border-radius:2px}
.pt{font-weight:600;font-size:.95rem;line-height:1.35}
.pt a{color:var(--fg);text-decoration:underline;text-decoration-color:var(--rule);text-decoration-thickness:1px;text-underline-offset:.18em}
.pt a:hover{color:var(--accent);text-decoration-color:currentColor}
.pv{font-size:.87rem;color:var(--muted);margin-top:.15rem}
.po{font-size:.92rem;line-height:1.5;margin-top:.3rem}
@media (max-width:599px){
  .plist li{grid-template-columns:88px minmax(0,1fr);column-gap:.85rem;row-gap:0;align-items:start}
  .plist li>div{display:contents}
  .plist li>.pth,.plist li>.nofig{grid-row:1/span 2}
  .plist .pt,.plist .pv{grid-column:2}
  .plist .po{grid-column:1/-1;margin-top:.5rem}
}

/* ------------------------------------------------------------ research interests */
.topics{list-style:none;margin:0;padding:0}
.topic{display:grid;gap:.7rem;padding:1.1rem 0;border-top:1px solid var(--rule)}
.topic img{width:100%;max-width:420px;aspect-ratio:4/3;object-fit:contain;background:var(--figmat);
  border:1px solid var(--rule);border-radius:3px}

/* ------------------------------------------------------------ in-page tabs (interests, publications) */
/* every section stays on the page; a tab only scrolls to it (smoothly unless reduced motion) */
@media (prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
.ptabs{display:flex;justify-content:space-between;border-bottom:1px solid var(--rule);margin:0 0 .3rem;
  position:sticky;top:var(--mnav,0px);z-index:5;background:var(--bg)}
.ptabs a{border-bottom:2px solid transparent;margin:0 0 -1px;padding:.55rem .15rem .5rem;color:var(--muted);
  display:flex;flex-direction:column;align-items:center;line-height:1.25;text-align:center}
.ptabs .lb{font-size:.9rem;font-weight:600}
.ptabs .nm{font-size:.78rem}
.ptabs a:hover{color:var(--accent);text-decoration:none}
.ptabs a[aria-current="true"]{color:var(--fg);border-bottom-color:var(--accent)}
@media (min-width:600px){
  .ptabs{justify-content:flex-start;gap:1.8rem}
  .ptabs .lb{font-size:.95rem}
  .ptabs a{flex-direction:row;align-items:baseline;gap:.4rem;padding:.55rem 0 .5rem;text-align:left}
}
@media (max-width:359px){.ptabs .lb{font-size:.82rem}}
.jsec{scroll-margin-top:calc(var(--mnav,0px) + var(--jump,2.6rem) + .6rem - 4rem)} /* html has scroll-padding-top:4rem */
.jsec+.jsec{margin-top:2.8rem}
h2.sec.band{margin:1.6rem 0 .2rem;padding:.5rem .8rem;background:var(--side);border-left:3px solid var(--accent);
  border-radius:0 3px 3px 0;font-size:1.2rem}
.jsec .topic:first-child,.jsec .yr:first-of-type{border-top:0}
.topic p.with{margin-top:.5rem;font-size:.87rem;color:var(--muted);line-height:1.45}

/* ------------------------------------------------------------ publications */
.yr{border-top:1px solid var(--rule);padding:.9rem 0 .3rem}
.yr h3{font-size:1rem;font-weight:650;color:var(--fg);margin:0 0 .4rem}
.pubs{list-style:none;margin:0;padding:0}
.pubs li{padding:.15rem 0 .95rem;font-size:.95rem;line-height:1.45}
.pubs .ti{font-weight:600;color:var(--fg)}
.pubs .au{margin-top:.1rem}
.pubs .au b{font-weight:inherit;text-decoration:underline;text-decoration-color:var(--rule);text-underline-offset:.2em}
.pubs .ven{color:var(--muted);font-size:.87rem;margin-top:.1rem}
.pubs .ven i{font-style:italic}
.pubs .doi{white-space:nowrap}
.pubs .kind{font-size:.72rem;font-weight:400;color:var(--muted);border:1px solid var(--rule);border-radius:3px;
  padding:0 .3rem;margin-left:.45rem;vertical-align:.1em;white-space:nowrap}
@media (min-width:720px){
  .yr{display:grid;grid-template-columns:4.2rem minmax(0,1fr);gap:1rem}
  .yr h3{margin:.05rem 0 0}
}

/* ------------------------------------------------ talks and funding (date | title | detail) */
.dlist{list-style:none;margin:0;padding:0}
.dlist li{padding:.75rem 0;border-top:1px solid var(--rule);display:grid;gap:.15rem}
.dlist li:last-child{border-bottom:1px solid var(--rule)}
.dlist .td{font-size:.87rem;color:var(--muted);white-space:nowrap}
.dlist .tt{font-weight:600;font-size:.95rem;line-height:1.4}
.dlist .te{font-size:.87rem;color:var(--muted);line-height:1.45}
.dlist .te+.te{margin-top:.15rem}
.dlist .te a{white-space:nowrap}
.dlist .st{color:var(--em);font-weight:600}
/* "New" marker (a rationed carmine marker) + the flyer call-to-action button */
.new{display:inline-block;margin-left:.45em;padding:.03em .42em .08em;border-radius:999px;
  background:var(--em);color:#FFF;font-size:.68em;font-weight:700;letter-spacing:.01em;
  line-height:1.5;vertical-align:.12em;white-space:nowrap;animation:twinkle 1.5s ease-in-out infinite}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]) .new{color:#2A0A14}}
:root[data-theme="dark"] .new{color:#2A0A14}
nav.nav .new,.mnav .new{font-size:.64em}
@keyframes twinkle{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(155,34,66,.45)}
  50%{opacity:.55;box-shadow:0 0 0 .28em rgba(155,34,66,0)}}
@media (prefers-reduced-motion:reduce){.new{animation:none}}

.ctas{display:flex;flex-wrap:wrap;gap:.6rem;margin:.75rem 0 .15rem}
a.cta{display:inline-flex;flex-direction:column;gap:.1rem;padding:.5rem .95rem;border-radius:4px;
  background:var(--accent);color:var(--bg);font-size:.95rem;font-weight:650;line-height:1.3;
  border:1px solid var(--accent)}
a.cta:hover{background:var(--accent-strong);border-color:var(--accent-strong);text-decoration:none}
a.cta .sub{font-size:.8rem;font-weight:400;opacity:.85}

/* Jobs: one project described, its openings indented underneath */
.proj{margin-top:2.4rem}
.proj h2.sec{margin-bottom:.2rem}
.pfull{font-size:.95rem;color:var(--muted);line-height:1.45;max-width:44rem}
.ptag{font-size:1.05rem;font-weight:650;color:var(--accent);margin:.7rem 0 .4rem}
.pbody{font-size:.98rem;line-height:1.6;max-width:44rem}
.pbody+.pbody{margin-top:.6rem}
.plead{font-size:.95rem;color:var(--muted);margin:.9rem 0 .2rem}
.dlist.sub{padding-left:.9rem;border-left:2px solid var(--rule)}
@media (min-width:600px){.dlist.sub{padding-left:1.4rem}}

.facts{display:grid;gap:.1rem .9rem;margin:.45rem 0 .1rem;font-size:.87rem;line-height:1.45}
.facts dt{color:var(--muted)}
.facts dd{margin:0}
.facts .rows{display:grid;grid-template-columns:auto minmax(0,1fr);gap:0 .6rem}
@media (min-width:460px){
  .facts>div{display:grid;grid-template-columns:8rem minmax(0,1fr);gap:.9rem}
}
@media (min-width:720px){
  .dlist li{grid-template-columns:5.6rem minmax(0,1fr);gap:1rem}
  .dlist .td{padding-top:.1rem}
}

/* ------------------------------------------------------------ footer */
footer.site{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--rule);color:var(--muted);font-size:.8rem}
.mlinks{display:flex;flex-wrap:wrap;gap:.3rem 1rem;margin-bottom:.8rem}
.mlinks a{color:var(--muted);font-size:.86rem}

/* ------------------------------------------------------------ last: hide phone parts on wide screens */
@media WIDE{.mtop,.mnav,.mlinks{display:none}}

/* ------------------------------------------------------------ figures on dark */
@media (prefers-color-scheme:dark){.hero img,.pth,.topic img,.photo{filter:brightness(.94)}}
"""


def site_css() -> str:
    """The complete stylesheet for the published site."""
    return (":root{" + _tokens(PALETTE["light"]) + ";color-scheme:light}\n"
            "@media (prefers-color-scheme:dark){:root{" + _tokens(PALETTE["dark"]) + ";color-scheme:dark}}\n"
            + _BODY.replace("WIDE", WIDE))
