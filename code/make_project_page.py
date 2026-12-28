"""The project page, docs/index.html (served at https://tugsuz.github.io/fomc-factor-structure/).

Run from inside code/:   python3 make_project_page.py

The numbers of the three moving figures are read from figures/moving/*.csv and written into the page. The drawing code is in
docs/lib.js and the styles are in docs/style.css. The table of canonical correlations is read from figures/canonical_correlations.csv.
"""
import json
import os

import pandas as pd

import paths

R = paths.ROOT
d=pd.read_csv(f"{R}/figures/moving/rolling_window_eigenvalues.csv")
ends=sorted(d.last_day.unique())
win=[]
for e in ends:
    w=d[d.last_day==e].sort_values("j")
    win.append({"a":w.first_day.iloc[0],"b":e,"r":int(w.r_ER_statement.iloc[0]),"s":[round(v,4) for v in w.share_statement],
                "m":[round(v,4) for v in w.control_median],"lo":[round(v,4) for v in w.control_p5],"hi":[round(v,4) for v in w.control_p95]})
q=pd.read_csv(f"{R}/figures/moving/daily_rolling_eigenvalues.csv")
dends=sorted(q.last_day.unique()); day=[]
for e in dends:
    w=q[q.last_day==e].sort_values("j")
    day.append({"a":w.first_day.iloc[0],"b":e,"s":[round(v,3) for v in w.fomc_x100],"m":[round(v,3) for v in w.random_median_x100],
                "lo":[round(v,3) for v in w.random_p5_x100],"hi":[round(v,3) for v in w.random_p95_x100]})
o=pd.read_csv(f"{R}/figures/moving/one_day_weight.csv")
one=[{"c":float(r.c),"r":int(r.r_ER),"p":int(r.place_of_the_day),"mu":[round(float(r[f"mu{k}_x100"]),3) for k in range(1,13)]} for _,r in o.iterrows()]
cc=pd.read_csv(f"{R}/figures/canonical_correlations.csv"); cc=cc[cc.version=="scaled"]
data=json.dumps({"win":win,"day":day,"one":one},separators=(",",":"))
GH="https://github.com/tugsuz/fomc-factor-structure"
rows="".join(f"<tr><td>{int(r.j)}</td><td class='n'>{r.statements:.2f}</td><td class='n'>{r.minutes:.2f}</td><td class='n'>{r.P_gap:.3f}</td></tr>" for r in cc.itertuples() if r.j<=4)
js=r'''
const D=JSON.parse(document.getElementById("data").textContent);
const pct=v=>Math.round(100*v)+"%", yr=s=>s.slice(0,4), J8=[1,2,3,4,5,6,7,8];
const tnum=s=>{const t=new Date(s);return t.getFullYear()+(t.getMonth()+t.getDate()/31)/12};
// 1. the 30-minute window
(function(){
  const host=document.getElementById("c1"),A=document.getElementById("c1a"),B=document.getElementById("c1b"),head=document.getElementById("c1h");
  const a=frame(A,{w:400,h:300,x:[.6,8.4],y:[0,.46],yt:[0,.1,.2,.3,.4],yf:pct,xt:J8,xl:"eigenvalue, largest first",label:"Share of each eigenvalue in the window"});
  const band=el("path",{class:"band"},a.svg),med=el("path",{class:"med"},a.svg),line=el("path",{class:"main"},a.svg),ds=dots(a.svg,8,"dot");
  const T=D.win.map(w=>tnum(w.b));
  const b=frame(B,{w:480,h:300,x:[T[0]-.4,T[T.length-1]+.4],y:[0,.46],yt:[0,.1,.2,.3,.4],yf:pct,xt:[2008,2011,2014,2017,2020,2023,2026],xl:"last statement day of the window",label:"Share of the first eigenvalue by window"});
  el("path",{class:"band",d:area(T,D.win.map(w=>w.lo[0]),D.win.map(w=>w.hi[0]),b.x,b.y)},b.svg);
  el("path",{class:"med",d:path(T,D.win.map(w=>w.m[0]),b.x,b.y)},b.svg);
  const tl=el("path",{class:"main"},b.svg),td=el("circle",{r:5.5,class:"dot"},b.svg),tt=el("text",{class:"lab","text-anchor":"middle"},b.svg);
  el("text",{class:"note","text-anchor":"end",x:b.x(T[T.length-1]),y:b.y(D.win[D.win.length-1].m[0])+18},b.svg).textContent="control days";
  player(host,D.win.length,i=>{const w=D.win[i];
    band.setAttribute("d",area(J8,w.lo,w.hi,a.x,a.y));med.setAttribute("d",path(J8,w.m,a.x,a.y));line.setAttribute("d",path(J8,w.s,a.x,a.y));
    setDots(ds,J8,w.s,a.x,a.y,k=>`Eigenvalue ${k+1}: ${(100*w.s[k]).toFixed(1)}% on statement days, ${(100*w.m[k]).toFixed(1)}% on control days (median)`);
    tl.setAttribute("d",path(T.slice(0,i+1),D.win.slice(0,i+1).map(v=>v.s[0]),b.x,b.y));
    td.setAttribute("cx",b.x(T[i]));td.setAttribute("cy",b.y(w.s[0]));tt.setAttribute("x",b.x(T[i]));tt.setAttribute("y",b.y(w.s[0])-11);tt.textContent=pct(w.s[0]);
    head.textContent=`24 statement days, ${yr(w.a)} to ${yr(w.b)}: `+(w.r>=1?"one common factor":"no common factor")+" beyond the market";
    return yr(w.a)+" to "+yr(w.b)},{fps:14,aria:"window",start:95});
})();
// 2. daily portfolios
(function(){
  const host=document.getElementById("c2"),A=document.getElementById("c2a"),head=document.getElementById("c2h");
  const a=frame(A,{w:560,h:300,x:[.6,8.4],y:[1.5,22],log:true,yt:[2,5,10,20],xt:J8,xl:"eigenvalue, largest first",yl:"100 × eigenvalue, log scale",label:"Eigenvalues of the daily portfolios"});
  const band=el("path",{class:"band"},a.svg),med=el("path",{class:"med"},a.svg),line=el("path",{class:"main"},a.svg),ds=dots(a.svg,8,"dot");
  let inside=0;D.day.forEach(w=>{if(w.s[0]>=w.lo[0]&&w.s[0]<=w.hi[0])inside++});
  document.getElementById("c2n").textContent=`In ${inside} of ${D.day.length} windows the first eigenvalue of the FOMC days is inside the band.`;
  player(host,D.day.length,i=>{const w=D.day[i];
    band.setAttribute("d",area(J8,w.lo,w.hi,a.x,a.y));med.setAttribute("d",path(J8,w.m,a.x,a.y));line.setAttribute("d",path(J8,w.s,a.x,a.y));
    setDots(ds,J8,w.s,a.x,a.y,k=>`Eigenvalue ${k+1}: ${w.s[k].toFixed(2)} on FOMC days, ${w.m[k].toFixed(2)} in random sets (median)`);
    head.textContent=`80 FOMC days, ${yr(w.a)} to ${yr(w.b)}`;return yr(w.a)+" to "+yr(w.b)},{fps:7,aria:"window"});
})();
// 3. one day
(function(){
  const host=document.getElementById("c3"),A=document.getElementById("c3a"),big=document.getElementById("c3r"),note=document.getElementById("c3n");
  const J=[1,2,3,4,5,6,7,8,9,10,11,12];
  const a=frame(A,{w:560,h:320,x:[.5,12.5],y:[.9,36],log:true,yt:[1,2,5,10,20],xt:J,xl:"eigenvalue, largest first",yl:"100 × eigenvalue, log scale",label:"Eigenvalues as the weight of one day rises"});
  el("path",{class:"ref",d:path(J,D.one[0].mu,a.x,a.y)},a.svg);
  const line=el("path",{class:"main"},a.svg),ds=dots(a.svg,12,"dot"),gap=el("line",{class:"gap"},a.svg),gl=el("text",{class:"note"},a.svg),dy=el("circle",{r:7.5,class:"day"},a.svg);el("title",{},dy).textContent="The eigenvalue that 27 January 2021 adds";
  const notes={1:"The first step is the steepest.",4:"The day splits the first step in two, so the fourth step wins.",2:"The day's eigenvalue is now close to the first.",0:"",3:"",5:""};
  const one=D.one.findIndex(v=>Math.abs(v.c-1)<1e-9);
  player(host,D.one.length,i=>{const w=D.one[i];
    line.setAttribute("d",path(J,w.mu,a.x,a.y));setDots(ds,J,w.mu,a.x,a.y,k=>`Eigenvalue ${k+1}: ${w.mu[k].toFixed(2)}`);
    if(w.c>=.4){dy.style.display="";dy.setAttribute("cx",a.x(w.p));dy.setAttribute("cy",a.y(w.mu[w.p-1]))}else dy.style.display="none";
    if(w.r>=1){gap.style.display="";gap.setAttribute("x1",a.x(w.r+.5));gap.setAttribute("x2",a.x(w.r+.5));gap.setAttribute("y1",a.y(w.mu[w.r]));gap.setAttribute("y2",a.y(w.mu[w.r-1]));
      gl.setAttribute("x",a.x(w.r+.5)+8);gl.setAttribute("y",(a.y(w.mu[w.r])+a.y(w.mu[w.r-1]))/2+4);gl.textContent="steepest step"}else{gap.style.display="none";gl.textContent=""}
    big.textContent=w.r;note.textContent=notes[w.r]||"";
    return "weight "+w.c.toFixed(2)+(i===one?" (the data)":"")},{fps:14,aria:"weight of the day",start:one,pause:i=>i===one,holdFrames:34});
})();
'''
html=f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Do FOMC statements change the factor structure of returns?</title>
<meta name="description" content="Factor counts for stock returns and interest rates around Federal Reserve statements. Term paper, November 2026.">
<link rel="stylesheet" href="style.css"></head><body><main>
<p class="by">Mehmet Tugsuz · Arizona State University · term paper, November 2026</p>
<h1>Do FOMC statements change the factor structure of returns?</h1>
<p class="lede">When the Federal Reserve releases a policy statement, one piece of news reaches every investor at the same minute. Does it add a new common factor to asset returns, or does it only move the factors that are always there?</p>
<div class="links"><a href="{GH}/blob/main/paper/Tugsuz_FOMC_factor_structure_term_paper.pdf">Paper (PDF, 24 pages)</a><a href="{GH}/blob/main/paper/Tugsuz_FOMC_factor_structure_slides.pdf">Slides</a><a href="{GH}">Code</a></div>

<h2>The short answer</h2>
<p>Over a whole day, no. Daily stock returns have the same factors on FOMC days as on other days, with the same loadings. In the 30 minutes around the statement, yes: stocks get one extra common factor, and it is an interest-rate factor. The estimators find it in 2013 to 2019 only.</p>
<p>The tool is a count, the number of common factors, estimated with the eigenvalue ratio of Ahn and Horenstein (2013) for the large stock panels and the GMM estimator of Ahn and Perez (2010) for the small panel of interest rates. The three figures below move. Each frame is computed from the data.</p>

<h2>1. The half hour around the statement</h2>
<div class="card" id="c1">
<h3>A factor appears on statement days, then fades</h3>
<p class="sub">201 stocks and ETFs, returns from 10 minutes before the statement to 20 minutes after it, market taken out. Each frame is a window of 24 statement days in a row, about three years. Control days are the same clock time one week earlier or later.</p>
<p class="head" id="c1h"></p>
<div class="two"><div><p class="ct">Share of each eigenvalue in this window</p><div id="c1a"></div></div><div><p class="ct">Share of the first eigenvalue, by window</p><div id="c1b"></div></div></div>
<div class="legend"><span><i></i>statement days</span><span><i class="m"></i>control days, median of 200 sets</span><span><i class="b"></i>control days, 5th to 95th percentile</span></div>
</div>
<p>On control days no eigenvalue stands out. On statement days the first eigenvalue rises to about 40 percent of the variation in the windows that end in 2016 to 2018, and falls back afterwards. In 2013 to 2019 the change of the two-year Treasury yield in the same window explains 51 percent of the variance of this factor, and the factor is gone once yields are taken out. The paper sets the three periods after a look at the data and says so.</p>

<h2>2. A whole day</h2>
<div class="card" id="c2">
<h3>Daily returns on FOMC days look like other days</h3>
<p class="sub">379 daily portfolios, each day scaled to the same weight, market taken out. Each frame is a window of 80 FOMC days in a row, about ten years. The band is 200 random sets of 80 days without Fed or macro news from the same years.</p>
<p class="head" id="c2h"></p>
<div class="two even"><div id="c2a"></div><div class="bigwrap"><p id="c2n"></p><p>Over all 260 FOMC days the first loading vector has a correlation of 0.978 with the one of the days without news. Random sets of days without news give a median of 0.983.</p></div></div>
<div class="legend"><span><i></i>FOMC days</span><span><i class="m"></i>random sets of days without news, median</span><span><i class="b"></i>5th to 95th percentile</span></div>
</div>
<p>A day mixes the half hour of the statement with all the other news of the day. The estimators find one factor beyond the market on FOMC days and one on days without news, the pooled panel also has one, and a direct check on residuals finds no factor that is special to FOMC days.</p>

<h2>3. One day can move the estimate</h2>
<div class="card" id="c3">
<h3>27 January 2021 turns one factor into four</h3>
<p class="sub">The same 379 portfolios on the 260 FOMC days, raw returns. The returns of one day are multiplied by a weight that rises from 0 to 2. At weight 1 the panel is the data.</p>
<div class="two even"><div id="c3a"></div><div class="bigwrap"><div class="big" id="c3r"></div><p>estimated number of factors<br>(eigenvalue ratio)</p><p id="c3n" style="min-height:3em"></p></div></div>
<div class="legend"><span><i></i>FOMC days</span><span><i class="r"></i>with the day at weight 0</span><span><i class="d"></i>eigenvalue that the day adds</span></div>
</div>
<p>One day can add only one eigenvalue. Here it lands between the first and the second, splits the largest gap in two, and a step that was always there becomes the steepest one. The estimate of four needs the new eigenvalue to fall into a narrow range. The day was large because of GameStop, not because of the statement: three portfolios returned 62, 46 and 24 percent. With each day scaled to the same weight the estimate is one, with and without that day.</p>

<h2>4. How many dimensions does the news have?</h2>
<p>If the extra factor in stocks is news about rates, the place to count its dimensions is the rate market. Futures on short rates and Treasury yields are more closely linked at statements than at releases of the minutes, where the Fed speaks but decides nothing.</p>
<table><tr><th>Canonical correlation between the two markets</th><th class="n">243 statements</th><th class="n">199 releases of minutes</th><th class="n">p of the gap</th></tr>{rows}</table>
<p class="sub">Six futures and six Treasury yields, 30-minute changes, each event scaled by its size. The p-value is one-sided, from 999 samples with the labels mixed up.</p>
<figure><img src="https://raw.githubusercontent.com/tugsuz/fomc-factor-structure/main/figures/fig2_one_panel.png" alt="The estimated number of factors inside one panel of rate series follows its largest possible value"><figcaption>One result is about the method. Inside a single panel of rate series the GMM estimate sits at the largest value it can reach and rises with the number of series. Artificial panels with two factors do the same once neighbouring contracts share noise. The two-market design replaced it.</figcaption></figure>

<h2>What is firm and what is not</h2>
<div class="two" style="grid-template-columns:1fr 1fr"><div><h3>Firm</h3><ul>
<li>Daily returns: no new factor and no break in the loadings.</li>
<li>The estimate of four factors in raw returns comes from one day.</li>
<li>In the 30 minutes around a statement there is one extra factor, tied to interest rates.</li>
<li>The first three canonical correlations between futures and yields are larger at statements.</li></ul></div>
<div><h3>Not firm</h3><ul>
<li>The period 2013 to 2019 was set after a look at the data.</li>
<li>Three shared rate factors at statements and two at minutes under two selection rules, two and one under the other two.</li>
<li>That gap of one is significant under one rule out of four.</li>
<li>The third shared factor rests on three series of similar maturity.</li></ul></div></div>

<h2>Data and code</h2>
<table><tr><th>Panel</th><th>Series</th><th>Periods</th><th>Source</th></tr>
<tr><td>Daily portfolios</td><td>379</td><td>260 FOMC days, 5,813 days without news, 1994 to 2026</td><td>Kenneth French data library</td></tr>
<tr><td>Daily stocks</td><td>710</td><td>the same day sets, 1994 to 2025</td><td>CRSP</td></tr>
<tr><td>30-minute window</td><td>171 stocks, 31 ETFs</td><td>167 statement days, 316 control days, 2005 to 2025</td><td>TAQ</td></tr>
<tr><td>Interest rates</td><td>12</td><td>243 statements, 199 releases of minutes</td><td>U.S. Monetary Policy Event-Study Database</td></tr></table>
<p>The <a href="{GH}">repository</a> has the estimators, the scripts behind each table and figure of the paper, and the scripts that make the moving figures on this page. Licensed data are not in it. The numbers behind the three moving figures are in <a href="{GH}/tree/main/figures/moving"><code>figures/moving</code></a> as CSV files.</p>
<p class="foot">Term paper for ECN 791 (Advanced Econometrics), W. P. Carey School of Business, Arizona State University. The M.S. applied project, <a href="https://tugsuz.github.io/fomc-rate-factors/">How many factors move interest rates at FOMC announcements?</a>, continues this work. Contact: <a href="mailto:mehmettugsuz@gmail.com">mehmettugsuz@gmail.com</a></p>
</main>
<script type="application/json" id="data">{data}</script>
<script src="lib.js"></script>
<script>{js}</script>
</body></html>'''
os.makedirs(os.path.join(R, "docs"), exist_ok=True)
with open(os.path.join(R, "docs", "index.html"), "w") as fh:
    fh.write(html)
open(os.path.join(R, "docs", ".nojekyll"), "w").close()
print("wrote docs/index.html")
