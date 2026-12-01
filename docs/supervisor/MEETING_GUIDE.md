# Jak poprowadzić spotkanie z promotorem

**Cel spotkania:** nie „pokazać gotową pracę”, tylko uzyskać trzy decyzje:

1. czy zakres RAG vs baseline i protokół oceny są wystarczające,
2. co zrobić z rozdziałami 1–2 po zmianie systemu,
3. czy system angielski jest akceptowalny.

**Czas:** 20–30 minut. **Nie rób live demo** — przy 10–40 s na odpowiedź spotkanie zamieni się w czekanie. Pokaż przygotowany transkrypt albo zrzut ekranu.

---

## Co zabrać

- [ ] Wydrukowany `STATUS_BRIEF.md` (1–2 strony).
- [ ] Wydrukowany `TRANSCRIPT.md` (jedna rozmowa + komentarze).
- [ ] Opcjonalnie `PILOT_RESULTS.md` — liczby i wykresy, jeśli chcesz pokazać wyniki.
- [ ] Laptop z repo i `results/` (na wypadek pytań o wyniki).
- [ ] Notatnik + długopis.
- [ ] Trzy pytania zapisane osobno, żeby ich nie zgubić.
- [ ] Wypełnione daty w timeline (albo gotowość do wpisania ich po spotkaniu).

Opcjonalnie: wyślij brief promotorowi dzień wcześniej, z krótkim maillem „chcę omówić zakres po zmianie wersji systemu”. Nie wysyłaj całego repo.

---

## Agenda (25 minut)

| Czas | Punkt | Co mówisz / robisz |
|---:|---|---|
| 2 min | Otwarcie | „Od ostatniej akceptacji rozdziałów projekt się rozwinął. Przyszłam z prototypem i planem ewaluacji, nie z gotową pracą. Chcę potwierdzić zakres, zanim zamrożę wersję.” |
| 5 min | Co się zmieniło | Przejdź przez sekcję 2 briefu: model, dual-index, ewaluacja, demo, powtarzalność. |
| 5 min | Co jest zrobione, a co pilotowe | Sekcja 3. Podkreśl: human evaluation jeszcze nie ma; automatyczne wyniki to pilot. Jeśli chcesz, pokaż `fig_pilot_rag_vs_baseline.png` — ale od razu dodaj zastrzeżenie, że to nie są finalne wyniki. |
| 8 min | Plan ewaluacji | Sekcja 4: 65 itemów, 3 raterów, E1/E2, rzetelność, procedura freeze. |
| 5 min | Trzy pytania | Sekcja 6. Zadaj je wprost, zapisz odpowiedzi. |
| — | Zamknięcie | „Czy mogę zamrozić wersję i zacząć generować pakiety, czy najpierw coś zmienić?” |

---

## Otwarcie — dosłowny skrypt

> „Dzień dobry. Od czasu zatwierdzenia rozdziałów 1–2 projekt znacząco się rozwinął: zmienił się model, retrieval jest dwuindeksowy, doszła ewaluacja RAG vs baseline z warunkami kontrolnymi i protokół oceny człowieka. Nie przychodzę z gotową pracą — przychodzę z prototypem i planem badania. Zależy mi na tym, żeby potwierdzić zakres, zanim zamrożę wersję i zbiorę oceny, bo każda późniejsza zmiana kodu unieważnia część ewaluacji.”

To zdanie robi trzy rzeczy: pokazuje postęp, ustawia uczciwe oczekiwania i wyjaśnia, dlaczego pytasz o decyzję teraz.

---

## Jak mówić o stanie projektu

- **O dobrych rzeczach:** „Pipeline działa end-to-end, mam testy, manifesty i powtarzalne środowisko. To jest warstwa inżynierska.”
- **O pilotach:** „Automatyczne wyniki są pilotem — służą do sprawdzenia, że metryki i statystyka działają. Nie traktuję ich jako finalnych wyników.”
- **O brakującym:** „Nie mam jeszcze ocen człowieka. To jest główne brakujące ogniwo i następny krok.”
- **O demo:** „Demo ma typowe ograniczenia modelu 3B: powtarzalność, ogólniki, czasem nietrafny retrieval. To materiał do error analysis, nie coś, co ukrywam.”

---

## Jak mówić o rozdziałach 1–2

Nie przepraszaj, że projekt się zmienił. To normalne. Powiedz:

> „Rozdziały 1–2 pisałam do wcześniejszej wersji systemu. Część teoretyczna i pytanie badawcze pozostają aktualne, ale wszędzie, gdzie opisują starą architekturę, model lub wyniki, wymagają aktualizacji. Chcę ustalić, czy zrobić to teraz, czy po wynikach — i czy mam przysłać mapę zmian.”

Jeśli promotor zapyta „to co się właściwie zmieniło?”, masz sekcję 2 briefu. Jeśli zapyta „czy trzeba przepisywać?”, odpowiedz:

> „Myślę, że nie od zera — raczej aktualizacja metodologii i wyników. Ale chcę to potwierdzić, zamiast zgadywać.”

---

## Trzy pytania — i dlaczego są ważne

### 1. Zakres

> „Czy RAG vs baseline i obecny protokół — 65 itemów, 3 raterów, E1/E2 jako współpierwszorzędne — jest wystarczający na magisterkę, czy coś zawęzić lub rozszerzyć?”

**Dlaczego:** to determinuje, czy za tydzień nie okaże się, że trzeba dorzucić 50 itemów albo drugą turę oceny. **Co zapisać:** liczbę itemów, raterów, ewentualne warunki dodatkowe.

### 2. Rozdziały 1–2

> „Czy po zmianie systemu rozdziały 1–2 wymagają tylko aktualizacji, czy przepisania? Czy mam przysłać mapę ‘stara wersja → nowa wersja’?”

**Dlaczego:** nie chcesz przepisywać zaakceptowanego tekstu bez potrzeby ani zostawić w nim nieaktualnych opisów. **Co zapisać:** zakres aktualizacji i termin.

### 3. Język

> „Czy system angielski jest akceptowalny, czy trzeba dodać polską ewaluację lub lokalizację? Jeśli tak — jaki minimum?”

**Dlaczego:** to może być duża zmiana zakresu. Lepiej wiedzieć teraz niż po zebraniu ocen. **Co zapisać:** czy angielski wystarcza, czy potrzebna polska warstwa i w jakim zakresie.

---

## Możliwe pytania promotora — gotowe odpowiedzi

| Pytanie promotora | Sugerowana odpowiedź |
|---|---|
| „Dlaczego model 3B, a nie większy?” | „Ze względu na CPU i powtarzalność w środowisku lokalnym. Większy model to future work; porównanie RAG vs baseline jest wewnątrz tego samego modelu, więc nie zależy od jego rozmiaru.” |
| „Dlaczego tylko 3 raterów?” | „Protokół zakłada minimum 2, planowane 3, w tym co najmniej jednego klinicystę. Rzetelność liczę ICC/kappa; jeśli będzie za niska, mam procedurę adjudykacji i sensitivity analysis. Mogę rozszerzyć, jeśli wymagania uczelni tego wymagają.” |
| „Co jeśli RAG nie wygra?” | „Wynik zerowy też jest wynikiem. Raportuję effect size i CI, a nie ‘no effect’. Jeśli RAG nie poprawia empatii, to jest ważny wniosek o ograniczeniach retrievalu.” |
| „Czy to jest nowość?” | „Nie twierdzę, że sam chatbot z RAG jest nowością. Wkładem jest rzetelne porównanie z placebo/oracle, dual-index, protokół oceny człowieka i analiza błędów.” |
| „Dlaczego angielski?” | „Korpus, model i test set są angielskie; chcę zachować spójność i powtarzalność. Polski jest objęty warstwą safety i testami, ale nie oceną człowieka. Jeśli to problem — proszę o minimum zakresu polskiej ewaluacji.” |
| „Najpierw popraw demo.” | „Rozumiem. Ale każda zmiana po rozpoczęciu oceny unieważnia ocenianą wersję. Chcę zamrozić wersję i ewentualne poprawki przenieść do error analysis lub future work — chyba że jakaś poprawka jest krytyczna przed freeze.” |
| „Ile to potrwa?” | „Zakładam ok. 8 tygodni; mogę zawęzić do 6, ale wtedy spada liczba raterów/itemów. Chcę ustalić priorytet: zakres czy termin.” |
| „Pokaż wyniki.” | „Mam pilot automatyczny, ale nie mam jeszcze ocen człowieka. Pilot pokazuje, że pipeline działa; primary outcomes będą po ocenie.” |

---

## Czego nie robić

- **Nie mów „to już gotowe”.** To zaproszenie do pytań, na które nie masz jeszcze wyników.
- **Nie rób live demo** bez potrzeby. Transkrypt jest bezpieczniejszy i bardziej skupia rozmowę na badaniu.
- **Nie pytaj „co mam zrobić?”** bez konkretów. Przyjdź z trzema pytaniami i propozycją.
- **Nie obiecuj perfekcji.** „Prototyp + ograniczenia + plan” brzmi dojrzalej niż „będzie idealnie”.
- **Nie zmieniaj kodu po spotkaniu**, jeśli promotor zatwierdzi freeze. Najpierw zamroź wersję, potem ocena.

---

## Po spotkaniu

1. **Wyślij follow-up** z podsumowaniem decyzji (3–5 punktów) tego samego dnia.
2. **Zapisz wersję:** commit/tag + hash; dopisz do briefu datę freeze.
3. **Zaktualizuj timeline** zgodnie z uwagami promotora.
4. **Wygeneruj i zamroź odpowiedzi** (`06_human_evaluation.py generate`), zapisz SHA-256.
5. **Nie zmieniaj promptów, modelu ani demo** do końca oceny.
6. **Zacznij pisać metodologię i protokół** równolegle — nie czekaj na wyniki.

---

## Szablon follow-upu

> Dzień dobry,
>
> dziękuję za spotkanie. Podsumowując ustalenia:
>
> 1. Zakres: [decyzja].
> 2. Rozdziały 1–2: [decyzja / termin].
> 3. Język: [decyzja].
>
> W najbliższych dniach zamrażam wersję [tag/hash] i zaczynam generowanie pakietów do oceny. Odezwę się z wynikami kalibracji i timeline'em.
>
> Pozdrawiam,

---

## Jedno zdanie na wejście

> „Przyszłam pokazać, że projekt dojrzał, i ustalić zakres, zanim zamrożę wersję — a nie udawać, że jest już skończony.”
