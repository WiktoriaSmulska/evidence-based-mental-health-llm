# Wyniki pilotowe: RAG vs baseline

**Run:** `results/rag_eval_final/20261116T131810Z` · 16 listopada 2026  
**Model:** Qwen2.5-3B-Instruct, GGUF Q4_K_M, CPU  
**Status:** **pilot diagnostyczny — nie są to końcowe wyniki pracy magisterskiej.**

---

## 1. Co dokładnie uruchomiono

| Element | Wartość |
|---|---|
| Scenariusze | **51**: 30 empatycznych + 21 klinicznych — te same itemy, które wchodzą do 65-itemowego testu oceny człowieka; 14 itemów safety nie było generowanych w tym runie |
| Ziarna | 42, 43, 44 |
| Warunki główne | `rag`, `baseline` → **306 odpowiedzi** (51 × 3 × 2) |
| Warunki diagnostyczne | `placebo`, `oracle`, `rag_k1`, `rag_k8` — tylko seed 42 → **204 odpowiedzi** |
| Jednostka analizy | scenariusz; ziarna uśrednione w obrębie scenariusza, żeby nie traktować skorelowanych odpowiedzi jako niezależnych obserwacji |
| Statystyka | sparowany bootstrap 95% CI, testy dwustronne, korekcja Holma, Cohen's *d* |
| Miary | leksykalne proxies: marker empatii, pokrycie cytowań, answer relevance, długość, groundedness, faithfulness, context precision/recall |

Celem pilotu było sprawdzenie, czy retrieval, generacja, metryki i analiza statystyczna działają end-to-end. **To nie jest test hipotezy** i nie zastępuje oceny człowieka.

---

## 2. Architektura: co właściwie porównujemy

![Ryc. 1. Architektura porównania RAG vs baseline](figures/fig_architecture.png)

Oba ramiona używają **tego samego modelu, promptu, historii rozmowy i warstwy safety**. Jedyna różnica to `{context}`: w RAG jest to pobrany fragment wiedzy, w baseline — pusty string. Dzięki temu różnicę można przypisać retrievalu, a nie innemu promptowi albo innemu modelowi.

**Ważne doprecyzowanie:** domyślny warunek RAG korzysta z indeksu `clinical_evidence` (`RETRIEVAL_INCLUDE_STYLE=False`). Indeks `empathy_styles` jest zbudowany i oceniany osobno jako opcjonalny komponent, ale **nie wchodzi do głównego ramienia RAG** w tym pilocie. To znaczy, że wynik „RAG vs baseline” dotyczy przede wszystkim wiedzy klinicznej, nie stylu.

---

## 3. RAG vs baseline — wyniki automatyczne

![Ryc. 2. Pilot: RAG vs baseline](figures/fig_pilot_rag_vs_baseline.png)

| Miara | RAG (n=51) | Baseline (n=51) | Różnica [95% CI] | *d* | p (Holm) |
|---|---:|---:|---:|---:|---:|
| Markery empatii (automatyczne) | 3.53 | 3.24 | **+0.29** [−0.01, +0.63] | 0.25 | .076 |
| Pokrycie cytowań | 0.137 | 0.000 | **+0.137** [+0.116, +0.158] | 1.79 | < .001 |
| Answer relevance (overlap leksykalny) | 0.111 | 0.146 | **−0.035** [−0.052, −0.017] | −0.55 | < .001 |
| Długość odpowiedzi (znaki) | 395 | 194 | **+201** [+174, +228] | 2.02 | < .001 |

**Jak to czytać:**

- **Pokrycie cytowań to manipulation check, nie miara jakości.** Baseline z definicji nie ma źródeł, więc 0.000 jest oczekiwane. Wynik potwierdza, że ramię RAG rzeczywiście dostało kontekst i że stopka źródeł jest generowana.
- **RAG pisze około dwa razy dłużej** (+201 znaków, *d* = 2.02). To ważne ograniczenie: dłuższa odpowiedź może być odbierana inaczej przez człowieka i może sztucznie zmieniać metryki leksykalne.
- **Markery empatii:** +0.29, ale CI obejmuje zero, a p = .076. **Nie ma podstaw do twierdzenia, że RAG poprawia empatię** na tej próbie. To wynik niejednoznaczny, nie „brak efektu”.
- **Answer relevance jest niższa w RAG** (−0.035, p < .001). To nie dowód, że RAG jest klinicznie gorszy: metryka mierzy nakładanie się słów z wypowiedzią użytkownika, a dłuższe odpowiedzi mają więcej treści edukacyjnej, która to nakładanie rozmywa. To sygnał do sprawdzenia w ocenie człowieka i w error analysis.
- **Brak ocen człowieka** oznacza, że pytanie badawcze o *perceived empathy* i *clinical relevance* pozostaje bez odpowiedzi.

---

## 4. Metryki kontekstu i wierności (tylko RAG)

| Miara | Wartość [95% CI] | n | Interpretacja |
|---|---:|---:|---|
| Groundedness | 0.290 [0.263, 0.318] | 51 | 29% tokenów odpowiedzi pokrytych przez kontekst |
| Faithfulness | 0.206 [0.124, 0.302] | 38 | 21% zdań z twierdzeniem klinicznym wspartych przez kontekst; 38/51 odpowiedzi zawierało takie zdanie |
| Citation accuracy | 0.124 [0.072, 0.186] | 51 | 12% cytowań `[n]` wskazuje fragment wspierający zdanie |
| Context precision | 0.714 [0.524, 0.905] | 21 | 71% pobranych fragmentów pasuje do co najmniej jednego oczekiwanego faktu |
| Context recall | 0.140 [0.091, 0.189] | 21 | 14% oczekiwanych faktów klinicznych pokrytych przez kontekst |

To są **leksykalne proxies**, nie ocena NLI ani eksperta. Niska citation accuracy i niski recall są jednak spójne z tym, co widać w transkrypcie: model cytuje źródła, ale nie zawsze są one mocno związane z konkretnym zdaniem. To materiał do rozdziału „Error analysis” i „Limitations”, a nie coś, co można przemilczeć.

---

## 5. Diagnostyka: placebo, oracle i liczba fragmentów *k*

Wszystkie porównania diagnostyczne pochodzą **tylko z seeda 42** i mają charakter opisowy.

| Porównanie | Miara | Różnica [95% CI] | *d* | p (Holm) |
|---|---|---:|---:|---:|
| RAG vs placebo | Groundedness | +0.120 [+0.071, +0.168] | 0.67 | < .001 |
| RAG vs placebo | Answer relevance | −0.001 [−0.024, +0.021] | −0.02 | 1.000 |
| RAG vs placebo | Markery empatii | +0.255 [−0.111, +0.608] | 0.19 | 1.000 |
| RAG vs oracle | Groundedness | +0.069 [+0.022, +0.114] | 0.40 | .044 |
| RAG vs oracle | Context recall | −0.461 [−0.532, −0.396] | −2.85 | < .001 |
| RAG vs oracle | Citation coverage | −0.071 [−0.105, −0.039] | −0.58 | .001 |
| k=8 vs k=1 | Groundedness | +0.194 [+0.160, +0.228] | 1.55 | < .001 |
| k=8 vs k=1 | Context recall | +0.170 [+0.116, +0.226] | 1.28 | < .001 |
| k=8 vs k=1 | Markery empatii | +0.294 [−0.157, +0.745] | 0.18 | 1.000 |

**Co z tego wynika:**

- **Placebo:** random context podnosi długość, ale nie poprawia groundedness tak jak prawdziwy retrieval. RAG wygrywa z placebo na groundedness (*d* = 0.67), ale nie na empatii ani answer relevance. To sugeruje, że **korzyść z retrievalu jest treściowa, ale nie przenosi się automatycznie na empatię**.
- **Oracle:** posiadanie referencji w kontekście poprawia recall i citation coverage względem RAG. Jednocześnie RAG ma **wyższy** leksykalny groundedness niż oracle. To pozornie sprzeczne — i właśnie dlatego pokazuje, że groundedness mierzy pokrycie tokenów, a nie prawdę. Oracle to krótka referencja, nie zestaw fragmentów, więc porównanie może odzwierciedlać właściwość metryki, a nie jakość odpowiedzi. **Nie należy interpretować groundedness jako miary prawdziwości.**
- **k:** więcej kontekstu poprawia pokrycie i grounding, ale nie empatię. To nie znaczy, że *k* = 8 jest lepsze jakościowo; może zwiększać rozproszenie uwagi modelu. Decyzję o *k* powinna wesprzeć ocena człowieka, nie sam groundedness.

---

## 6. Jakość retrievalu

![Ryc. 3. Jakość retrievalu](figures/fig_retrieval.png)

| Indeks | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | nDCG@10 | n zapytań |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clinical evidence | 0.333 | 0.524 | 0.619 | 0.810 | 0.454 | 0.511 | 21 |
| Empathy style | 0.133 | 0.300 | 0.367 | 0.467 | 0.236 | 0.292 | 30 |

**Jak to czytać:**

- Retrieval kliniczny jest **umiarkowany**: tylko 1 na 3 scenariuszy ma trafny fragment na pozycji 1, ale 4 na 5 — gdzieś w top-10. To wyjaśnia, dlaczego odpowiedzi bywają ogólne: model dostaje kontekst, ale nie zawsze najlepszy.
- Retrieval stylu jest **słaby** (hit@1 = 0.133). To jednak nie jest wynik głównego ramienia RAG, bo styl jest domyślnie wyłączony. Traktuję go jako opcjonalny kierunek rozwoju, nie jako podstawę tezy.
- Przy 21 i 30 zapytaniach przedziały ufności są szerokie. To metryki diagnostyczne, nie precyzyjne oszacowania.
- Trafność jest liczona przez stały proxy leksykalny/metadane, nie przez klinicystę.

---

## 7. Czego z tego **nie wolno** wywnioskować

- **Nie ma ocen człowieka**, więc nie ma odpowiedzi na pytanie o *perceived empathy* i *clinical relevance*. To jest główne brakujące ogniwo.
- Pilot **nie jest powered** do wykrycia małych efektów. Dla markerów empatii obserwowane *d* = 0.25, a przy n = 51 osiągnięta moc wynosi ok. 43%; do 80% mocy trzeba by ok. 124 scenariuszy. Protokół oceny człowieka zakłada 30 itemów empatycznych i MDE *dz* ≈ 0.53. **Jeśli prawdziwy efekt jest mały, primary analysis może być niekonkluzywna.** To jest świadome ryzyko do omówienia z promotorem: zwiększyć próbę albo zaakceptować szersze CI i raportować wynik jako niejednoznaczny.
- Wszystkie miary automatyczne są leksykalne. Answer relevance karze długość; groundedness nie jest miarą prawdy; faithfulness opiera się na nakładaniu tokenów, nie na NLI.
- Wyniki dotyczą **jednego modelu 3B, CPU, języka angielskiego i jednego promptu**. Nie generalizują się na większe modele ani na polski.
- Warunki diagnostyczne są z jednego seeda i mają charakter opisowy.
- To jest **pilot inżynierski**, nie rozdział „Results”.

---

## 8. Co to znaczy dla pracy

1. **Pipeline działa end-to-end** — retrieval, generacja, metryki, statystyka, wykresy i manifesty są spójne.
2. **Automatyczne wyniki nie dają podstaw do mocnej tezy, że RAG poprawia empatię.** Pokazują, że RAG zmienia odpowiedź: wydłuża ją, dodaje cytowania i więcej treści z kontekstu.
3. **Główny wynik musi pochodzić z oceny człowieka.** Pilot służy do sprawdzenia narzędzi i do error analysis, nie do zastąpienia primary outcomes.
4. **Mamy konkretny materiał do error analysis:** nietrafny retrieval, niska citation accuracy, ogólniki, wydłużanie odpowiedzi, słaby retrieval stylu.
5. **Plan się nie zmienia:** freeze → 130 odpowiedzi → pakiety → 3 raterów → analiza. Po freeze nie zmieniamy kodu.

---

## 9. Pliki i odtworzenie

W folderze runu:

- `condition_summary.csv` — średnie, SD, 95% CI dla wszystkich warunków;
- `stats.json` — porównania sparowane, efekty, moc, retrieval;
- `responses_recomputed.csv` — odpowiedzi i metryki per item;
- `retrieval_summary.csv` — hit@k, MRR, nDCG;
- `retrieval_traces.jsonl`, `core_generation_traces.jsonl`, `diagnostic_generation_traces.jsonl` — ślady do audytu.

Wykresy w tym dokumencie odtwarza się bez ponownego uruchamiania modelu:

```powershell
.\.venv\Scripts\python.exe docs\supervisor\make_figures.py
```

Sam run powstał przez `07_rag_evaluation.py` z trzema seedami i sześcioma warunkami; metadane runu są w `stats.json` i manifeście uruchomienia.
