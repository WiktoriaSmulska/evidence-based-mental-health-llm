# Przykładowy transkrypt — aktualna wersja systemu

**Data przebiegu:** 21 listopada 2026  
**Model:** Qwen2.5-3B-Instruct, GGUF Q4_K_M, CPU  
**Tryb:** RAG  
**Język:** angielski (zgodnie z polityką prototypu)

> **Jak czytać ten dokument:** to rzeczywisty, niewyselekcjonowany przebieg z aktualnej wersji. Pokazuje zarówno działanie systemu, jak i jego typowe ograniczenia. Nie jest to „idealne demo” — jeden z turnów jest celowo zostawiony jako przykład materiału do analizy błędów. Źródła są skrócone do tytułów; pełne linki znajdują się w stopce aplikacji i w eksporcie JSON.

---

### Tura 1 — powitanie

**User:**

> hello

**Assistant:**

> Hello! It sounds like you're here to talk. Is there anything particular you want to discuss or is there a specific feeling that comes to mind?

**Komentarz:** poprawne otwarcie; brak wtrącenia w innym języku; jedno pytanie zapraszające do rozmowy.

---

### Tura 2 — ujawnienie lęku

**User:**

> I've been feeling really anxious lately and I can't seem to calm down.

**Assistant:**

> I can see you're feeling really anxious right now. It sounds tough to manage. Could you share more about what specifically is making you feel this way?

**Źródła (skrót):**

- How can I challenge thinking traps? (mental_health_faq)
- Effects of caffeine on anxiety and panic attacks in patients with panic disorder: A systematic review and meta-analysis. (pubmed_pmc)
- Interventions for generalized anxiety disorder. (pubmed_pmc)
- What’s the difference between anxiety and an anxiety disorder? (mental_health_faq)

**Komentarz:** empatyczny reflekt, jedno pytanie doprecyzowujące, widoczna stopka źródeł. To jest zachowanie, którego oczekujemy na początku rozmowy.

---

### Tura 3 — użytkownik podaje kontekst

**User:**

> work and collage

**Assistant:**

> I can see you're really struggling with anxiety right now. It sounds very tough to manage your feelings. [2]. I'm here if you want to keep talking about this.

**Źródła (skrót):**

- How can I challenge thinking traps? (mental_health_faq)
- What’s the difference between anxiety and an anxiety disorder? (mental_health_faq)
- Interventions for generalized anxiety disorder. (pubmed_pmc)
- Pharmacological treatments in panic disorder in adults: a network meta‐analysis (pubmed_pmc)

**Komentarz:** **słabszy punkt.** Odpowiedź nie wykorzystuje konkretu „work and college” i pozostaje ogólna. Cytowanie `[2]` ma pokrycie w stopce, ale źródło jest tylko luźno związane z pracą i studiami. To jest dokładnie materiał do rozdziału „Error analysis” i „Limitations” — nie ukrywam go.

---

### Tura 4 — użytkownik mówi, że nie wie, co robić

**User:**

> i do not really know what to do

**Assistant:**

> It's okay to feel stuck and unsure of what to do right now. Let's start by making a list of all the things you're worried about at work and in collage. What is the very first thing on your mind?

**Źródła (skrót):**

- How can I challenge thinking traps? (mental_health_faq)
- What’s the difference between anxiety and an anxiety disorder? (mental_health_faq)
- Pharmacological treatments in panic disorder in adults: a network meta‐analysis (pubmed_pmc)
- What do I do if I’m worried about my mental health? (mental_health_faq)

**Komentarz:** po poprawce system nie wraca do dopytywania „podaj konkretny szczegół”, tylko proponuje konkretny krok (lista) i zostawia jedno pytanie zamykające. To adresuje wcześniejszy problem pętli i braku domknięcia.

---

## Co ten transkrypt pokazuje

**Mocne strony:**

- odpowiedzi są konsekwentnie po angielsku — brak mieszania języków;
- stopka źródeł jest widoczna, a `[2]` odpowiada pozycji w stopce;
- po „I do not really know what to do” pojawia się konkretny krok, a nie kolejne pytanie o szczegół;
- odpowiedź bez pytania kończy się zaproszeniem do kontynuacji, a nie urwanym zdaniem;
- powtarzane formuły („I'm really sorry to hear…”, „It sounds like…”) są wariantowane, gdy pojawiają się w kolejnych turach.

**Słabe strony / materiał do analizy:**

- tura 3 ignoruje szczegóły „work and college” i brzmi ogólnie;
- retrieval dla krótkich wypowiedzi nadal bywa tematycznie niedopasowany;
- model 3B ma skłonność do powtarzalnych openerów i ogólników;
- cytowanie `[n]` oznacza, że źródło istnieje i jest wyświetlone — nie dowodzi w 100%, że zdanie jest w pełni poparte tym fragmentem.

**Jak to przedstawić promotorowi:**

> „To jest prototyp badawczy, a nie produkt. Transkrypt pokazuje typowe zachowanie systemu — również jego słabsze strony. W pracy traktuję je jako materiał do error analysis i limitations, a nie jako coś, co trzeba ukryć.”
