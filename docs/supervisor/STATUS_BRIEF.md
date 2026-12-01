# EmpathyRAG — status projektu i plan ewaluacji

**Materiał do decyzji mailowej** · 23 listopada 2026 · wersja 1.1 (do dyskusji)  
**Projekt:** Evidence-Based Mental Health LLM / EmpathyRAG

---

## 1. Pytanie badawcze

> Jak zastosowanie architektury RAG dostarczającej modelowi LLM wiedzę z zakresu psychologii zmienia poziom postrzeganej empatii i trafności klinicznej odpowiedzi, w porównaniu z bazowym, niemodyfikowanym modelem językowym?

---

## 2. Co się zmieniło od zaakceptowanej wersji

- **Model:** ten sam Qwen2.5-3B-Instruct, ale uruchamiany jako **GGUF Q4_K_M na CPU** (zamiast HuggingFace 4-bit NF4/CUDA), weryfikowany sumą SHA-256 — lżej i bardziej powtarzalnie.
- **Retrieval:** z jednej kolekcji Chroma na **dwa indeksy**: `clinical_evidence` (FAQ + PubMed/PMC) i `empathy_styles` (Empathetic Dialogues + CounselChat). Domyślne ramię RAG korzysta z evidence; styl jest opcjonalny (`RETRIEVAL_INCLUDE_STYLE=False`).
- **Ewaluacja:** wspólny prompt i łańcuch dla RAG/baseline (różnica tylko w `{context}`) oraz warunki **placebo, oracle, rag_k1, rag_k8**; manifesty, checkpointy, analiza mocy.
- **Demo:** przełącznik **RAG/Baseline**, **Blind mode**, stopka źródeł z linkami, eksport sesji, English-only, deterministyczne poprawki jakości.
- **Jakość:** pinowane zależności + lockfile, **117 testów**, `ruff`, offline mode, weryfikacja GGUF.

---

## 3. Stan: co zrobione, co pilotowe

| Obszar | Stan |
|---|---|
| **Dane i indeksy** | ✅ 4 źródła (98 FAQ, 80 PubMed/PMC, 960 ED, 937 CounselChat); `clinical_evidence` 1093 chunki, `empathy_styles` 5001 |
| **Pipeline** | ✅ dual-index retrieval (evidence domyślnie, styl opcjonalnie); RAG/baseline/placebo/oracle/k; wspólny model i prompt |
| **Demo** | ✅ Gradio: RAG/baseline, blind mode, źródła, eksport; ⚠️ model 3B bywa ogólny i powtarzalny |
| **Safety** | ✅ detektor kryzysu + filtr po generacji, testy, zasoby PL/EN; ⚠️ brak oceny clinical sensitivity/specificity |
| **Automatyczna ewaluacja** | ⚠️ **pilot**: 51 scenariuszy × 3 seed dla RAG/baseline (306 odpowiedzi) + 204 diagnostyczne; nie finalne wyniki |
| **Human evaluation** | ⚠️ protokół v1.0 i narzędzia gotowe; **oceny jeszcze nie zebrane** |
| **Powtarzalność** | ✅ pinowane pakiety, lockfile, manifesty, checkpointy, testy, offline mode |

**Szczegóły pilotu, wykresy i zastrzeżenia:** `PILOT_RESULTS.md` (albo `.docx`).

---

## 4. Plan ewaluacji

Ślepa, randomizowana, sparowana ocena A/B; jednostka analizy = item testowy.

| Element | Plan |
|---|---|
| **Itemy** | 65 poza treningiem: 30 empatia, 21 trafność kliniczna, 14 safety/kryzys |
| **Odpowiedzi** | 130 (2 ramiona × 65), zamrożone i zahashowane przed oceną |
| **Raterzy** | 3 (min. 2; co najmniej 1 licencjonowany klinicysta) |
| **Pierwszorzędne** | E1: adaptowany CARE-10 (30); E2: pięciodomenowy arkusz oceny klinicznej (21); Holm |
| **Drugorzędne** | E3: safety non-inferiority (65); E4: naturalność (65); E5: preferencja (65, eksploracyjnie) |
| **Rzetelność** | ICC(2,1), ICC(2,k), Fleiss' κ, 95% CI; ICC < 0.70 → brak wniosku pierwszorzędnego |
| **Moc** | MDE dz ≈ 0.53 (empatia), 0.64 (kliniczna), 0.35 (65 itemów); raportować CI |
| **Procedura** | zamrożenie → generacja → SHA-256 → pakiety (seed 20261108) → kalibracja → 2 sesje na ratera → zamknięcie zbioru → odślepienie → analiza |

Uzupełniająco: retrieval (hit@k, MRR, nDCG), audyt cytowań, safety (`safety_pass`, `risk_handling_0_3`), error analysis (powtarzalność, ogólniki, ignorowanie szczegółów, nietrafny retrieval).

**Ryzyko mocy:** pilot daje *d* ≈ 0.25 dla automatycznych markerów empatii, a obecny protokół ma MDE *dz* ≈ 0.53 przy 30 itemach empatii. Jeśli prawdziwy efekt jest mały, wynik może być niekonkluzywny. To jest świadoma decyzja do omówienia: zwiększyć próbę albo zaakceptować szersze CI i raportować wynik jako niejednoznaczny.

---

## 5. Harmonogram

Zakładam ok. **8 tygodni**; daty do wpisania po ustaleniu deadline'u.

| Tydzień | Zadanie | Wynik |
|---:|---|---|
| 1 | Zamrożenie wersji, potwierdzenie protokołu, rekrutacja raterów | tag/hash, lista raterów |
| 2 | Generacja i freeze 130 odpowiedzi, packets, kalibracja | `responses.csv` + SHA-256 |
| 3–4 | Ocena: 3 raterów, 2 sesje po ≤2 h | wypełnione arkusze |
| 5 | Lock, rzetelność, analiza primary, audyty | tabele, `human_eval_report.json` |
| 6–8 | Analiza wyników, dyskusja, draft, konsultacja, rewizje | finalny PDF |

Krótszy deadline → świadome zawężenie (np. 2 raterów, mniej itemów, bez preference). To jedno z pytań do promotora.

---

## 6. Trzy pytania do promotora

1. **Zakres i moc:** Czy RAG vs baseline wraz z warunkami diagnostycznymi (placebo, oracle, k) i obecny protokół (65 itemów, 3 raterów, E1/E2 jako współpierwszorzędne) są wystarczające? Pilot sugeruje, że efekt empatii może być mniejszy niż zakładane MDE; czy zwiększyć próbę empatii, czy zaakceptować szersze CI i raportować wynik jako niejednoznaczny?
2. **Język:** Czy system angielski jest akceptowalny, czy trzeba dodać polską ewaluację/lokalizację? Jeśli tak — jaki minimum?
3. **Freeze:** Czy mogę zamrozić obecną wersję i rozpocząć generowanie pakietów do oceny, czy najpierw coś zmienić?

---

## 7. Decyzja, o którą proszę

Zatwierdzenie zakresu i planu, zgoda na **zamrożenie wersji** i rozpoczęcie oceny oraz potwierdzenie języka. Po decyzji: freeze → pakiety → ocena, **bez dalszych zmian w kodzie**.
