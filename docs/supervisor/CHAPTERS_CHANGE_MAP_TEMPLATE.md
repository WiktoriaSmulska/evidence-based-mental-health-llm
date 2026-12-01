# Mapa zmian: rozdziały 1–2 → nowa wersja systemu

Wypełnij tę tabelę po przejrzeniu zaakceptowanych rozdziałów. Celem jest pokazanie promotorowi, co zostaje, co wymaga aktualizacji, a co trzeba przepisać — zamiast przepisywania całości „na wyczucie”.

**Rozdział 1 — [tytuł]**

| Podrozdział | Co było w starej wersji | Co jest teraz | Decyzja |
|---|---|---|---|
| 1.1 |  |  | zostaje / aktualizacja / przepisać |
| 1.2 |  |  |  |
| 1.3 |  |  |  |

**Rozdział 2 — [tytuł]**

| Podrozdział | Co było w starej wersji | Co jest teraz | Decyzja |
|---|---|---|---|
| 2.1 |  |  | zostaje / aktualizacja / przepisać |
| 2.2 |  |  |  |
| 2.3 |  |  |  |

## Typowe rzeczy do sprawdzenia

- [ ] Opis modelu: HF 4-bit NF4 → GGUF Q4_K_M na CPU.
- [ ] Opis retrievalu: jedna kolekcja → dual-index (`clinical_evidence`, `empathy_styles`).
- [ ] Opis ewaluacji: czy są stare metryki/ liczby, które trzeba oznaczyć jako pilot?
- [ ] Opis demo: czy jest wzmianka o braku blind mode / eksportu / przełącznika RAG-baseline?
- [ ] Wszystkie liczby i tabele: czy pochodzą z aktualnego pilotu czy ze starej wersji?
- [ ] Pytanie badawcze i hipotezy: czy nadal odpowiadają obecnemu protokołowi?
- [ ] Literatura: czy nie trzeba dodać pozycji o RAG, empatii i ocenie człowieka?
- [ ] Ograniczenia: czy są aktualne (3B, CPU, English-only, heuristic safety)?

## Jak to wykorzystać na spotkaniu

Nie pokazuj wypełnionej tabeli, jeśli nie zdążysz. Wystarczy powiedzieć:

> „Mam mapę zmian: część teoretyczna zostaje, metodologia wymaga aktualizacji, a stare liczby oznaczę jako pilot. Chcę potwierdzić, czy robić to teraz, czy po wynikach.”
