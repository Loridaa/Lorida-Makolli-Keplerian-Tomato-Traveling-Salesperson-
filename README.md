# Lorida Makolli – SpOC-4 Keplerian Tomato Traveling Salesperson


Projekt për lëndën **Dizajni dhe Analiza e Algoritmeve**.
Sfida: <https://optimise.esa.int/challenge/spoc-4-keplerian-tomato-traveling-salesperson/About>
Të dhënat zyrtare: <https://github.com/esa/SpOC4> (dosja *Challenge 2*).

**I njëjti kod** zgjidh të tre nivelet. Ndryshon vetëm skedari hyrës:

```bash
python solve.py --level easy   --time 14400   # 49 domate
python solve.py --level medium --time 14400   # 181 domate
python solve.py --level hard   --time 28800   # 1051 domate
```
Çdo ekzekutim fillon nga zgjidhja më e mirë e ruajtur (*warm start*) dhe e ruan të renë
vetëm nëse është më e mirë; `--fresh` e nis kërkimin nga zero, `--seed` ndryshon rastësinë.

## Rezultatet (mission time, ditë – sa më e vogël aq më mirë)

| Niveli | Domate | Rezultati ynë | Skedari për dorëzim |
|---|---|---|---|
| easy   | 49   | **114.917** | `submissions/easy_submission.json` |
| medium | 181  | **158.769** | `submissions/medium_submission.json` |
| hard   | 1051 | **303.448** | `submissions/hard_submission.json` |

Të gjitha zgjidhjet janë kontrolluar me `validate.py` (ΔV ≤ 100 m/s për çdo transfer,
maksimum 5 përjashtime ≤ 600 m/s, renditje kronologjike, permutacion i plotë) **dhe me
pykep 2**, vlerësuesin zyrtar të ESA-s: të treja **FEASIBLE** (diferenca ≤ 2·10⁻⁷ m/s).

### Progresi
| Versioni | easy | medium | hard |
|---|---|---|---|
| GRASP + DP + local search | 114.947 | 169.992 | 319.771 |
| + warm start, ekzekutime të gjata | 114.947 | 166.552 | 310.495 |
| + lëvizje të reja + ILS | **114.917** | **158.769** | **303.448** |

### Grafikët e misioneve
Inklinacioni i domates së vizituar sipas kohës (e kuqe = orbita e lartë, blu = orbita e ulët,
vijat portokalli = 5 përjashtimet).

![easy](plots/easy.png)
![medium](plots/medium.png)
![hard](plots/hard.png)

## Problemi shkurt

* Çdo domate është në një orbitë Kepleriane rreth Hënës (a, e, i, Ω, ω, M).
* Duhet t'i vizitojmë **të gjitha** (një herë secilën) në kohën më të shkurtër.
* Transferi `i → j` që niset në kohën `t` dhe zgjat `tof` kushton
  ΔV = min mbi zgjidhjet e problemit të Lambert-it (të dy drejtimet, deri në 20 rrotullime).
* Çdo transfer duhet ΔV ≤ 100 m/s, përveç maksimum **5** transfereve me ΔV ≤ 600 m/s.
* Vektori i vendimit: `x = [t_1..t_{N-1}, tof_1..tof_{N-1}, π_1..π_N]`,
  objektivi `f = t_{N-1} + tof_{N-1}`.

Struktura e instancave (e zbuluar nga analiza e të dhënave): dy “shtresa” orbitash
(a ≈ 15 000 km dhe a ≈ 3 740 km), grupe (cluster) me inklinacion ≈ 0°, 90°, 180°
dhe një “shkallë” (ladder) domatesh në orbitën e lartë që lidh 0° → 90° → 180°.
Kalimi mes shtresave kushton ≈ 515 m/s (Hohmann) ⇒ duhen përjashtimet.

## Algoritmi (kodi në `kttsp/`)

1. **Zgjidhësi Lambert** (`lambert.py`) – port i vektorizuar në NumPy i algoritmit të Izzo (2015),
   identik me `pykep.lambert_problem` që përdor vlerësuesi zyrtar. Llogarit me qindra mijëra
   transfere në sekondë, pa pasur nevojë për pykep.
2. **Earliest-arrival search** (`transfer.py`) – për një çift `i → j` dhe kohë `t` gjen
   `(t_dep ≥ t, tof)` me kohën më të hershme të mbërritjes që plotëson ΔV ≤ limit:
   rrjetë e trashë 2-D (hapi ∝ periudha orbitale) në dritare kohore që dyfishohen
   + rafinim lokal me rrjeta gjithnjë më të imta.
3. **Rendi udhëzues statik** (`static_order.py`) – kosto statike (ndryshimi i planit
   orbital + Hohmann) → TSP-path me Nearest-Neighbour + 2-opt + Or-opt.
   Ky rend ndan problemin në **segmente** të lidhura me përjashtime.
4. **Konstruksion greedy i varur nga koha** (`solver.py: construct`) – nga domatja aktuale,
   shqyrtohen (screening i vektorizuar) deri në W domate të segmentit aktual dhe zgjidhet ajo
   që arrihet **më herët**. Një invariant garanton që asnjë domate nuk mbetet “e bllokuar”
   (pjesa e mbetur e segmentit mund të vizitohet gjithmonë me transfere të lira).
5. **DP për përjashtimet** (`dp_exceptions`) – për renditje fikse, vetia **FIFO**
   (të mbërrish më herët nuk është kurrë më keq, sepse lejohet pritja) jep
   programim dinamik optimal mbi gjendjet (pozicioni, përjashtime të përdorura).
6. **Local search** (`local_search`) – lëvizje Or-opt në dritare; një lëvizje pranohet
   vetëm nëse koha e mbërritjes në pozicionin e parë të pandryshuar zvogëlohet
   (sipas FIFO kjo garanton përmirësim global) dhe ndryshimi propagohet përpara
   vetëm sa kohë që kohët ndryshojnë.
7. **Multi-start (GRASP)** – rende udhëzuese me zhurmë, dritare W të ndryshme dhe zgjedhje
   gjysmë-të rastësishme; ruhet më e mira.
8. **Iterated Local Search (ILS)** – lëvizje të rastësishme (zhvendosje blloqesh 1–3 domate,
   kthim segmentesh / 2-opt i varur nga koha, ndërrime, *double bridge*); kur arrihet një
   optimum lokal, zgjidhja "trazohet" pak (*kick*) dhe optimizohet sërish, duke ruajtur
   gjithmonë më të mirën.
9. **Warm start** – çdo ekzekutim fillon nga zgjidhja më e mirë e ruajtur, prandaj rezultati
   nuk përkeqësohet kurrë.

### Kompleksiteti (përafërsisht)
* Lambert: O(1) për transfer (≤ 15 iteracione Householder për çdo degë × ≤ 41 degë).
* Earliest-arrival: O((H/h)²) vlerësime Lambert (H = dritarja kohore, h = hapi).
* Konstruksioni: O(N · W · G) ku G = madhësia e rrjetës së screening-ut.
* DP: O(N · (E_spare+1)) thirrje earliest-arrival.
* Local search: O(N · w² · w) thirrje për një kalim (w = dritarja e lëvizjeve).

## Si ta ekzekutosh

### VS Code (lokalisht) – e rekomanduar për easy/medium
```bash
pip install -r requirements.txt
python solve.py --level easy --time 900
python validate.py easy
python plot_solution.py easy
```
`solve.py` ruan zgjidhjen vetëm nëse është më e mirë se ajo e ruajtur në `solutions/`
dhe krijon automatikisht `submissions/<level>_submission.json`.

### Kontrolli zyrtar me pykep
pykep 2 nuk ka paketë `pip` për Windows; instalohet me Miniconda (conda-forge):
```bash
conda create -y -n pykep_env --override-channels -c conda-forge python=3.11 "pykep<3" numpy matplotlib
conda activate pykep_env
python validate.py easy --pykep      # duhet: FEASIBLE
python validate.py medium --pykep
python validate.py hard --pykep
```

## Dorëzimi në optimise.esa.int
1. Hyr në llogari → sfida *Keplerian Tomato Traveling Salesperson* → **Submit**.
2. Ngarko `submissions/easy_submission.json` (pastaj medium, hard).
3. Nëse platforma ankohet për `problem`, kontrollo në tab-in *Problems* ID-në e saktë dhe
   ndryshoje te `PROBLEM_ID` në `solve.py` (aktualisht `small` / `medium` / `large`), pastaj
   `python make_submissions.py`.

## Struktura
```
kttsp/lambert.py        zgjidhësi Lambert (Izzo) i vektorizuar
kttsp/problem.py        leximi i instancës, efemeridet, vlerësuesi
kttsp/transfer.py       kërkimi earliest-arrival
kttsp/static_order.py   rendi udhëzues (TSP statik)
kttsp/solver.py         konstruksioni, DP, local search, multi-start
solve.py                pika hyrëse (e njëjta për 3 nivelet)
validate.py             kontrolli i zgjidhjeve (+ pykep opsional)
make_submissions.py     rikrijon JSON-et e dorëzimit nga solutions/
plot_solution.py        grafiku i misionit
analyze.py              kohët sipas rajoneve (për raportin)
problems/               instancat zyrtare (ESA, GPL-3.0)
solutions/              zgjidhjet më të mira (vektori x)
submissions/            skedarët JSON për dorëzim
```
## Analiza dhe kufizimet
* **easy:** shkalla ka hapa 6°, dhe 12° kërkojnë ≥ 120 m/s, prandaj renditja brenda saj është
  pothuajse e detyruar. Edhe me kohë ideale për çdo transfer, kjo strukturë jep ≈ 106.7 ditë.
  Për zgjidhjen 114.917 kemi verifikuar se:
  1. çdo transfer është mbërritja më e hershme e mundshme (kontroll me rrjetë 0.005 ditë);
  2. asnjë renditje brenda 6 grupeve (3 në orbitën e ulët, 3 në të lartën) nuk e përmirëson;
  3. asnjë nga 78 pozicionet alternative të kalimit te grupi 90° i ulët nuk e përmirëson;
  4. ILS me > 70 000 *kicks* dhe një ekzekutim i pavarur 8-orësh nga zero
     (`--fresh --seed 11`, rezultati 116.735) nuk e kaluan.

  Pra 114.917 është optimumi i kësaj familjeje rrugësh. Rezultatet rreth 111.76 në leaderboard
  tregojnë se ekziston një strukturë globalisht e ndryshme, të cilën kërkimi ynë lokal nuk e arrin.
  Gjatë kontrollit gjetëm edhe pika të izoluara ku zgjidhësi Lambert jep ΔV artificialisht të ulët
  (artefakte numerike: p.sh. 73 m/s në një pikë, ≈ 336 m/s në pikat fqinje 0.0005 ditë larg),
  të cilat i kemi shmangur qëllimisht.
* **medium / hard:** pjesa më e madhe e kohës shkon te shkalla e orbitës së lartë
  (`python analyze.py hard`); ILS dhe ekzekutimet e gjata kanë dhënë përmirësimet më të mëdha.
