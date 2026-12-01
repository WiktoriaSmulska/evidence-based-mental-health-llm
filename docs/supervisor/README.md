# Pakiet do kontaktu z promotorem

Ten folder zawiera materiały do przekazania promotorowi — mailem albo na spotkaniu.

## Pliki

| Plik | Do czego służy | Dla kogo |
|---|---|---|
| `EMAIL_TO_SUPERVISOR.md` | Gotowy szkic emaila: pytanie badawcze, zmiany, wyniki pilotu, ryzyka i trzy pytania | do wysłania |
| `STATUS_BRIEF.md` / `.docx` | 1–2 stronicowe podsumowanie: pytanie badawcze, zmiany, stan, plan, harmonogram, pytania | dla promotora |
| `PILOT_RESULTS.md` / `.docx` | Pilot RAG vs baseline: wykresy, liczby, interpretacja i jawne zastrzeżenia | dla promotora |
| `TRANSCRIPT.md` / `.docx` | Rzeczywisty przebieg rozmowy (RAG) z komentarzami i ograniczeniami | dla promotora |
| `figures/` | Trzy wykresy: architektura, RAG vs baseline, jakość retrievalu | do pokazania / wydruku |
| `MEETING_GUIDE.md` / `.docx` | Agenda i ściąga, jeśli jednak dojdzie do spotkania | opcjonalnie dla Ciebie |
| `make_figures.py` | Odtwarza wykresy z zamrożonych wyników (nie uruchamia modelu) | pomocniczo |
| `render_docx.py` | Odświeża pliki `.docx` po zmianach w Markdown | pomocniczo |

## Jeśli wysyłasz email (zalecane)

1. Otwórz `EMAIL_TO_SUPERVISOR.md` i uzupełnij `[data]` oraz `[Imię i nazwisko]`.
2. Sprawdź, czy w mailu są trzy pytania: **zakres/moc**, **język**, **freeze**.
3. Załącz:
   - `STATUS_BRIEF.docx`,
   - `PILOT_RESULTS.docx`,
   - `TRANSCRIPT.docx`.
4. Nie załączaj całego repo ani plików pomocniczych.
5. Po odpowiedzi zapisz decyzje i zamroź wersję (`git tag` + hash).

## Jeśli dojdzie do spotkania

1. Przeczytaj `MEETING_GUIDE.md`.
2. Wydrukuj `STATUS_BRIEF` i `TRANSCRIPT`.
3. **Nie rób live demo** — wystarczy transkrypt lub zrzut ekranu.
4. Weź brief, transkrypt i trzy pytania.

## Co pokazać, jeśli promotor zapyta o wyniki

- **„Jak to działa?”** → `fig_architecture.png`: dwa ramiona różnią się tylko `{context}`.
- **„Czy RAG wygrywa?”** → `fig_pilot_rag_vs_baseline.png`: RAG wydłuża odpowiedzi i dodaje cytowania, ale markery empatii są niejednoznaczne (p = .076).
- **„Czy retrieval jest dobry?”** → `fig_retrieval.png`: hit@5 = 0.62 dla evidence, 0.37 dla stylu; to nie jest mocna strona.
- **„To są finalne wyniki?”** → nie. To pilot diagnostyczny; primary outcomes pochodzą z oceny człowieka.

## Najważniejsze zasady

- Nie mów, że projekt jest „gotowy” — to prototyp z planem ewaluacji.
- Nie ukrywaj słabych stron demo — pokaż je jako materiał do `Error analysis` i `Limitations`.
- Nie przepraszaj, że wersja się zmieniła — to normalny etap pracy.
- Nie zmieniaj kodu po rozpoczęciu oceny człowieka.
- Trzy pytania zadaj wprost i zapisz odpowiedzi.

## Wersje do druku

Pliki `.docx` są już wygenerowane. Jeśli zmienisz Markdown, odśwież je:

```powershell
.\.venv\Scripts\python.exe docs\supervisor\render_docx.py
```

Markdown pozostaje źródłem treści; `.docx` służy do wydruku lub wysłania promotorowi.
