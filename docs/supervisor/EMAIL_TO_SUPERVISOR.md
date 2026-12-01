Temat: EmpathyRAG — status projektu i wyniki pilotowe

Dzień dobry,

zamiast spotkania chciałabym podsumować mailowo stan projektu i prosić o odpowiedź na trzy pytania. Nie przesyłam gotowej pracy — opisuję prototyp badawczy i wyniki pilotowe. Zależy mi na potwierdzeniu zakresu, zanim zamrożę wersję i rozpocznę ocenę człowieka.

1. Pytanie badawcze

Jak zastosowanie architektury RAG dostarczającej modelowi LLM wiedzę z zakresu psychologii zmienia poziom postrzeganej empatii i trafności klinicznej odpowiedzi, w porównaniu z bazowym, niemodyfikowanym modelem językowym?

2. Co się zmieniło od zaakceptowanej wersji

- Model: ten sam Qwen2.5-3B-Instruct, ale uruchamiany jako GGUF Q4_K_M na CPU (zamiast HuggingFace 4-bit NF4/CUDA), weryfikowany sumą SHA-256 — lżej i bardziej powtarzalnie.
- Retrieval: z jednej kolekcji Chroma na dwa indeksy: clinical_evidence (FAQ + PubMed/PMC) i empathy_styles (Empathetic Dialogues + CounselChat). Domyślne ramię RAG korzysta z evidence; styl jest opcjonalny (RETRIEVAL_INCLUDE_STYLE=False).
- Ewaluacja: wspólny prompt i łańcuch dla RAG i baseline (różnica tylko w {context}) oraz warunki diagnostyczne placebo, oracle, rag_k1, rag_k8. Doszły manifesty runów, checkpointy i analiza mocy.
- Demo: przełącznik RAG/Baseline, blind mode, stopka źródeł z linkami, eksport sesji do JSON, polityka English-only i deterministyczne poprawki jakości (pętle, cytowania, domknięcia).
- Jakość i powtarzalność: pinowane zależności + requirements.lock, 117 testów, ruff, offline mode, weryfikacja GGUF, manifesty i hashe.

3. Co jest pilotowe, a nie finalne

- Pilot automatyczny to wstępna diagnoza, nie wynik końcowy: 51 scenariuszy × 3 seed to za mało do wniosków konfirmacyjnych.
- Brakuje oceny człowieka — bez niej nie odpowiadamy na pytanie o perceived empathy i clinical relevance.
- Miary automatyczne są leksykalnymi miarami zastępczymi (proxies), a nie oceną NLI ani eksperta.
- Warunki diagnostyczne placebo/oracle/k pochodzą tylko z seeda 42 i mają charakter opisowy.
- Wyniki dotyczą modelu 3B; nie zakładam, że przenoszą się na większe modele.

4. Co pokazuje pilot

- RAG vs baseline: RAG pisze około dwa razy dłużej (+201 znaków, d = 2.02) i ma więcej cytowań (pokrycie 0.137 vs 0.000; to kontrola manipulacji, a nie miara jakości).
- Markery empatii: 3.53 vs 3.24, różnica +0.29, 95% CI od −0.01 do +0.63, p = .076. Nie ma podstaw do twierdzenia, że RAG poprawia empatię na tej próbie. To wynik niejednoznaczny, nie "brak efektu".
- Answer relevance: 0.111 vs 0.146, czyli niżej w RAG (p < .001). To metryka nakładania słów; dłuższe odpowiedzi mają więcej treści edukacyjnej, która rozmywa wynik. Nie traktuję tego jako dowodu, że RAG jest klinicznie gorszy — to sygnał do oceny człowieka i error analysis.
- Groundedness 0.290, faithfulness 0.206 (n = 38), citation accuracy 0.124, context recall 0.140 (n = 21). To niskie wartości i wyraźny sygnał, że retrieval i cytowania wymagają audytu.
- Diagnostyka placebo/oracle: RAG wygrywa z placebo na groundedness (+0.120; d = 0.67), ale nie na empatii. RAG ma też wyższy leksykalny groundedness niż oracle — to pokazuje, że metryka mierzy pokrycie tokenów, a nie prawdę.
- Retrieval: evidence hit@1 = 0.333, hit@5 = 0.619, hit@10 = 0.810; MRR@10 = 0.454, nDCG@10 = 0.511. Styl: hit@1 = 0.133, hit@5 = 0.367. Retrieval kliniczny jest umiarkowany, styl słaby; styl jest jednak opcjonalny i domyślnie wyłączony.
- Wniosek: RAG zmienia odpowiedzi i dodaje kontekst, ale pilot nie daje podstaw do mocnej tezy, że poprawia empatię. To musi zmierzyć ocena człowieka.

5. Z czym mamy problem / co jest martwiące

- Największe ryzyko: brak oceny człowieka. Protokół i narzędzia są gotowe, ale bez zebranych ocen nie odpowiadamy na pytanie badawcze. Dochodzi ryzyko rekrutacji raterów i niskiej rzetelności — jeśli ICC < 0.70, nie będę formułować wniosku pierwszorzędnego.
- Moc badania: pilot daje d ≈ 0.25 dla automatycznych markerów empatii, a MDE w protokole to dz ≈ 0.53 przy 30 itemach empatii. Jeśli prawdziwy efekt jest mały, badanie może być niekonkluzywne. To wymaga decyzji: zwiększyć próbę albo zaakceptować szersze CI i raportować wynik jako niejednoznaczny.
- Retrieval: evidence hit@1 = 0.333, hit@5 = 0.619; style hit@1 = 0.133. Model czasem dostaje kontekst tylko luźno związany z pytaniem. W transkrypcie widać to w turze, w której model pomija szczegóły o pracy i studiach. To ograniczenie retrievera i modelu 3B; ewentualne poprawki musiałyby nastąpić przed zamrożeniem wersji.
- Cytowania i grounding: citation accuracy = 0.124, groundedness = 0.290, faithfulness = 0.206. Model cytuje źródła, ale nie zawsze trafnie; część odpowiedzi jest tylko luźno oparta na kontekście. To wymaga audytu i error analysis — nie traktuję tych metryk jako dowodu prawdy.
- Zachowanie modelu: RAG pisze około dwa razy dłużej niż baseline, bywa powtarzalny i ogólny; czasem nie wykorzystuje konkretów użytkownika. Dłuższe odpowiedzi mogą zawyżać wrażenie „pomocności” i utrudniać ocenę. To materiał do error analysis i limitations, nie ukrywam go.
- Safety i język: detektor kryzysu jest heurystyczny — brak systematycznej oceny czułości i swoistości; system jest angielski, więc polski kontekst nie jest objęty oceną człowieka. To może być duża zmiana zakresu, jeśli polska ewaluacja jest wymagana.

Nie ukrywam tych punktów, bo część z nich może zmienić zakres. Dlatego pytam o zakres i moc przed zamrożeniem wersji, a nie po zebraniu ocen.

6. Trzy pytania

1. Zakres i moc: Czy RAG vs baseline wraz z warunkami diagnostycznymi (placebo, oracle, k) i obecny protokół — 65 itemów, 3 raterów, E1/E2 jako współpierwszorzędne — są wystarczające? Pilot sugeruje, że efekt empatii może być mniejszy niż zakładane MDE; czy zwiększyć próbę empatii, czy zaakceptować szersze CI i raportować wynik jako niejednoznaczny?
2. Język: Czy system angielski jest akceptowalny, czy trzeba dodać polską ewaluację lub lokalizację? Jeśli tak — jaki minimum?
3. Zamrożenie wersji: Czy mogę zamrozić obecną wersję i rozpocząć ocenę, czy najpierw coś zmienić?

Będę wdzięczna za odpowiedź do [data]. Po decyzji zamrażam wersję (tag + hash) i zaczynam ocenę. Nie planuję zmian w kodzie po zamrożeniu.

Z poważaniem,
[Imię i nazwisko]
