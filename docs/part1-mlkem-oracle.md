# Część 1 — ML-KEM i Decryption Failure Oracle

## 1. Cel i zakres

Moduł realizuje cztery zadania: analizę ML-KEM w kontekście publikacji, środowisko
lokalne z prawdziwym ML-KEM, symulator binarnej wyroczni o regulowanym poziomie
błędów oraz weryfikację poprawności obu komponentów. Zgodnie z założeniami
repozytorium moduły wnioskowania pracują na danych syntetycznych.

Badana publikacja to Q. Guo, D. Nabokov i T. Johansson, *Unlocking the True
Potential of Decryption Failure Oracles: A Hybrid Adaptive-LDPC Attack on ML-KEM
Using Imperfect Oracles*, USENIX Security 2026 [1]. Tabela 1 wskazuje około 2400
zapytań przy trafności wyroczni 95% dla ML-KEM-512 oraz około 2950 dla ML-KEM-768
przy tej samej trafności. Są to wyniki autorów, nie wyniki niniejszego modułu.

## 2. ML-KEM według FIPS 203

ML-KEM (Module-Lattice-Based Key-Encapsulation Mechanism) służy do uzgodnienia
32-bajtowego wspólnego sekretu. Jego bezpieczeństwo wiąże się z trudnością
problemu Module Learning With Errors (Module-LWE). Uczestnicy komunikacji
wykonują trzy podstawowe operacje [2, §7]:

1. KeyGen generuje klucz enkapsulacji ek i klucz dekapsulacji dk.
2. Encaps(ek) zwraca parę (K, c): wspólny sekret oraz szyfrogram.
3. Decaps(dk, c) zwraca K′. Dla poprawnej enkapsulacji oczekuje się K = K′
   z przytłaczającym prawdopodobieństwem.

ML-KEM wykorzystuje wewnętrzny mechanizm szyfrowania kluczem publicznym
K-PKE. Współczynniki wielomianów należą do pierścienia
R_q = Z_q[X]/(X^256+1), gdzie q = 3329. K-PKE używa małych wektorów
tajnych i wektorów szumu z rozkładów dwumianowych centrowanych oraz
operacji NTT dla wydajnego mnożenia wielomianów. W poprawnym procesie
szyfrowania szum umożliwia ukrycie informacji o kluczu, a odszyfrowanie
usuwa składnik związany z wektorem tajnym i odzyskuje zakodowaną wiadomość
przez zaokrąglenie. Kompresja szyfrogramu wprowadza dodatkową niedokładność.

Na schematycznym poziomie, pomijając kompresję i reprezentację NTT, klucz
publiczny K-PKE zawiera t = A s + e. Szyfrowanie wykorzystuje świeże małe
wektory r, e₁ i e₂, tworząc u = Aᵀr + e₁ oraz v = tᵀr + e₂ + Encode(m).
Różnica v − sᵀu = Encode(m) + eᵀr + e₂ − sᵀe₁ jest bliska zakodowanej
wiadomości, ale nie idealnie jej równa. Niewielki łączny błąd jest tolerowany
przez dekodowanie; zbyt duży może zmienić wynik zaokrąglenia. W rzeczywistym
ML-KEM dochodzą operacje kompresji/dekompresji i transformacja FO.
Szczegóły standardowych procedur: FIPS 203 §5–7 i publikacja §2.1.

| Parametr | ML-KEM-512 | ML-KEM-768 | ML-KEM-1024 |
|---|---:|---:|---:|
| n | 256 | 256 | 256 |
| q | 3329 | 3329 | 3329 |
| k (w publikacji d) | 2 | 3 | 4 |
| η₁ | 3 | 2 | 2 |
| η₂ | 2 | 2 | 2 |
| dᵤ, dᵥ | 10, 4 | 10, 4 | 11, 5 |
| Długość ek (B) | 800 | 1184 | 1568 |
| Długość dk (B) | 1632 | 2400 | 3168 |
| Długość c (B) | 768 | 1088 | 1568 |
| Długość K (B) | 32 | 32 | 32 |
| Prawdopodobieństwo naturalnej awarii dekapsulacji | 2^(-138.8) | 2^(-164.8) | 2^(-174.8) |

Źródło: FIPS 203, tabele 1–3. Długość dk odnosi się do surowego formatu
standardu, nie do pliku PEM stosowanego przez OpenSSL.

### 2.1. Rola transformacji Fujisaki–Okamoto

K-PKE nie jest samodzielnym szyfrowaniem odpornym na ataki z wybranym
szyfrogramem. W ML-KEM dekapsulacja odzyskuje kandydat na wiadomość m′,
wyznacza kandydat na sekret i odtwarza szyfrogram. W przypadku niezgodności
szyfrogramów mechanizm implicit rejection zwraca zastępczy sekret zamiast
jawnej flagi błędu (FIPS 203, algorytm 18). Dla poprawnych formatów wejścia
API dekapsulacji zwraca 32 bajty również wtedy, gdy nastąpiło wewnętrzne
odrzucenie. Nie oznacza to, że każdy zwrócony sekret jest poprawnym
sekretem przesyłającego.

### 2.2. Co mierzy wyrocznia w pracy Guo, Nabokov i Johansson?

W §2 i §3.1 publikacji DF oznacza sygnał o tym, że wynik wewnętrznego
odszyfrowania różni się od wiadomości odniesienia. W naszej konwencji:
B=0 to zgodność, B=1 to niezgodność, niezależnie od tego, na której pozycji
nastąpiła różnica. To nie jest normalnie udostępniane przez ML-KEM API.
Model publikacji zakłada możliwość obserwacji sygnału bocznego
(np. czasowego, energetycznego lub mikroarchitektonicznego), który może
ujawniać taki stan z błędami klasyfikacji.

Rozróżniamy:
- naturalny błąd dekapsulacji uczciwie utworzonego szyfrogramu (bardzo rzadki);
- wewnętrzne niepowodzenie względem wiadomości odniesienia (zdarzenie B);
- błędną odpowiedź wyroczni na dane zdarzenie (P(Y≠B)=1−ρ).

Nie wolno utożsamiać 5% błędu wyroczni z 5% błędów deszyfrowania ML-KEM.
Porównanie wspólnych sekretów w lokalnym teście posiadacza obydwu sekretów
jest wyłącznie testem poprawności, a nie rzeczywistą wyrocznią DF.

Autorzy łączą odpowiednio informacyjne obserwacje z adaptacyjnym wyborem
zapytań i dekoderem LDPC / belief propagation. Model kanału z §3.1 jest tu
zachowany bez zmiany rozkładu szumu, natomiast konstruowanie kryptograficznych
zapytań zależnych od współczynników klucza oraz pozyskiwanie sygnału fizycznego
nie są implementowane. Ten moduł nie realizuje odzyskiwania klucza.
Rozszerzona wersja odwzorowuje jednak operacje kodowania i końcowego
dekodowania wiadomości z algorytmów 14–15 FIPS 203. Zdarzenie B jest wyliczane
automatycznie z różnicy pomiędzy syntetyczną wiadomością odniesienia i wynikiem
dekodowania. Szczegóły, osobny eksperyment i wyniki teoretyczne:
[Laboratorium dekodowania](part1-decoder-lab.md).

## 3. Środowisko testowe

- Python 3.12; nowe moduły używają wyłącznie biblioteki standardowej.
- OpenSSL 3.5 lub nowszy z obsługą ML-KEM [3, 4]. Sprawdzić poleceniami
  `openssl version` i `openssl list -kem-algorithms`.
- Pozostałe moduły repozytorium zachowują własne wymagania z
  `requirements.txt`.

Implementacja `mlkem_oracle/kem_lab.py` wywołuje standardowe operacje
OpenSSL z użyciem argumentów subprocess, bez powłoki. W każdej próbie
tworzy niezależny klucz, enkapsuluje i dekapsuluje prawidłowy szyfrogram.
Sprawdza długość szyfrogramu, długość sekretu i zgodność sekretów.
Pliki tymczasowe zawierające klucz i sekret usuwane są przez
TemporaryDirectory także po wyjątku. Wynik nie zawiera materiału kluczowego.
Nie jest to własna implementacja kryptografii od podstaw. Test nie jest
formalnym testem zgodności FIPS (KAT/ACVP) ani audytem odporności na
kanały boczne.

Uruchomienie z katalogu głównego repozytorium:

```powershell
python --version
openssl version
openssl list -kem-algorithms
python -m examples.mlkem_smoke --algorithm ML-KEM-512 --trials 3
python -m examples.mlkem_smoke --algorithm all --trials 3
```

Jeżeli OpenSSL nie jest w PATH, parametr `--openssl` może wskazywać
absolutną ścieżkę wykonywalnego pliku OpenSSL (np. na Windows).
Testy używają zmiennej środowiskowej `OPENSSL_EXE` lub polecenia openssl.
Brak obsługi ML-KEM powoduje komunikat błędu, nie zastąpienie prawdziwego
algorytmu atrapą.

## 4. Model zaszumionej wyroczni

Niech B oznacza prawdziwy syntetyczny bit DF, a Y obserwację. Przyjmujemy
ρ ∈ [0.5, 1] oraz niezależny E ∼ Bernoulli(1−ρ).

Y = B XOR E

| P(Y=y \| B=b) | Y=0 | Y=1 |
|---|---:|---:|
| B=0 | ρ | 1−ρ |
| B=1 | 1−ρ | ρ |

Model jest dwuwejściowym symetrycznym kanałem bez pamięci. Przy ρ=1
obserwacje są idealne; przy ρ=0.5 bit nie przekazuje informacji o B.
Statystyczne odchylenia empirycznej dokładności od ρ wynikają z losowości,
a nie z automatycznej zmiany konfiguracji. Zakładamy niezależność i
jednakową stopę błędu dla obu klas. Nie modelujemy szumu skorelowanego,
zmiennej trafności ani fizycznego kanału bocznego.

`SimulatedDFOracle(accuracy=0.95, seed=42)` realizuje powyższy kanał
przez porównanie kolejnej jednostajnej liczby pseudolosowej z ρ.
`seed` zapewnia powtarzalność eksperymentu syntetycznego, ale nie wpływa na
losowość kryptograficzną OpenSSL. Konwencję błędu zastosowano konsekwentnie
w macierzy pomyłek i interfejsie.

### 4.1. Automatyczne źródło zdarzenia DF (rozszerzenie)

`decoder_lab.py` generuje świeży losowy 32-bajtowy tekst, koduje go do
256 współczynników zgodnie z FIPS 203, dodaje niezależne syntetyczne zaburzenia
i dekoduje tekst. B=1 wtedy i tylko wtedy, gdy tekst po dekodowaniu różni się
od tekstu odniesienia. Dopiero potem stosowany jest kanał szumu obserwacji.
Rozkład zaburzeń jest kontrolowanym rozkładem jednostajnym, nie rozkładem
naturalnego błędu ML-KEM. Symulator nie otrzymuje szyfrogramu ani materiału
kluczowego. `SyntheticDecoderOracle.query()` nie wymaga podania B.

## 5. Kontrakt dla zespołu (części 2–4)

| API | Wejście | Wyjście |
|---|---|---|
| SimulatedDFOracle(accuracy, seed=…) | ρ oraz opcjonalne ziarno | instancja kanału |
| observe(clean_bit) | 0 lub 1 z modelu syntetycznego | zaszumiony bit 0/1 |
| observe_messages(reference, decoded) | dwie syntetyczne wiadomości po 32 bajty | zaszumiony bit |
| accuracy, error_rate | — | ρ, 1−ρ |
| queries | — | liczba prawidłowych wywołań observe |
| SyntheticDecoderOracle(amplitude, accuracy, decoder_seed=…, oracle_seed=…) | parametry syntetycznego eksperymentu | instancja kanału z dekoderem |
| query() | brak (sam generuje syntetyczną próbę) | zaszumiony bit 0/1 |
| run_roundtrip(algorithm) | nazwa wariantu ML-KEM | RoundtripResult (diagnostyka bez kluczy) |

W modelu syntetycznym prawdziwy bit dostarcza warstwa eksperymentu, a nie
algorytm podejmujący decyzje. Konsument (strategia / BP) otrzymuje
wyłącznie obserwację i założoną trafność, nie informację o tym, czy bit
został przekłamany. Przykład samodzielnego interfejsu:

```python
from mlkem_oracle import SimulatedDFOracle

oracle = SimulatedDFOracle(accuracy=0.95, seed=42)
truth_labels = (0, 1, 0, 1)  # wyłącznie dane syntetyczne
observations = [oracle.observe(b) for b in truth_labels]
print(observations, oracle.queries)
```

Dla istniejącego `ldpc.discrete_experiment.binary_likelihood` obserwacja
to ten sam rodzaj bitu, a `oracle.accuracy` zastępuje parametr accuracy w
funkcji. Istniejąca funkcja wymaga 0.5 < ρ ≤ 1: przypadek ρ=0.5 testujemy
tylko na poziomie kanału. Zachowano oryginalną część 3 i jej mechanizm
parowania prób, dzięki czemu nie zmieniono dotychczasowych wyników.
Nie jest to jeszcze zintegrowany eksperyment końcowy (zadanie części 4).

## 6. Weryfikacja poprawności

```powershell
python -m unittest discover -s tests/mlkem_oracle -v
python -m examples.oracle_benchmark --seed 42 --per-class 10000
python -m examples.decoder_benchmark
```

Testy:
- wszystkie trzy warianty ML-KEM: zgodność sekretu i długości szyfrogramu;
- odrzucanie niepoprawnego wariantu oraz wykrycie braku backendu;
- wyrocznia idealna, powtarzalność z ziarnem, walidacja parametrów,
  binarność wejścia oraz licznik wywołań;
- porównanie syntetycznych wiadomości;
- osobne częstości błędów dla B=0 i B=1; poziomy 50, 80, 90, 95, 99 i 100%;
- kontrola sum macierzy pomyłek i przedziałów Wilsona;
- dodatkowo 10 testów stopnia kodowania/dekodowania, w tym pełna enumeracja
  3329 reszt, zgodność z teoretycznym prawdopodobieństwem błędu i rozdzielenie
  obu rodzajów losowości.

### Wyniki faktycznego uruchomienia

Środowisko: Linux, Python 3.12.16, OpenSSL 3.5.10. Wszystkie 23 metody
testowych unittest przeszło pomyślnie. W niezależnym przykładzie
każdy z trzech wariantów ML-KEM przetestowano trzy razy: 9/9 zgodnych
sekretów po 32 bajty. Nie estymuje to naturalnej awarii o częstości
rzędu 2^(-138.8) lub mniejszej.

W każdym poziomie ρ symulator otrzymał 10 000 bitów B=0 i 10 000 bitów B=1,
naprzemiennie. Dla porównywalności użyto tego samego ziarna 42 (wyniki
różnych poziomów są więc sparowane). Przedziały 95% obliczono metodą
Wilsona osobno dla każdego poziomu.

| Ustawione ρ | Trafność | FPR (P(Y=1 \| B=0)) | FNR (P(Y=0 \| B=1)) | 95% CI trafności |
|---:|---:|---:|---:|---:|
| 100% | 100.000% | 0.00% | 0.00% | 99.981–100.000% |
| 99% | 98.990% | 1.00% | 1.02% | 98.842–99.119% |
| 95% | 94.945% | 5.23% | 4.88% | 94.633–95.240% |
| 90% | 89.985% | 10.12% | 9.91% | 89.561–90.393% |
| 80% | 79.945% | 20.17% | 19.94% | 79.384–80.494% |
| 50% | 49.655% | 50.34% | 50.35% | 48.962–50.348% |

Przy ρ=0.95: TN=9477, FP=523, FN=488, TP=9512; liczba poprawnych
obserwacji 18 989, błędnych 1011. Ustawione 95% należy do przedziału
ufności. Obie warunkowe stopy błędu są bliskie zakładanym 5%.

Dane: [part1-calibration.csv](part1-calibration.csv),
[part1-roundtrip.json](part1-roundtrip.json) i [part1-test-run.txt](part1-test-run.txt).
Wyniki odnoszą się do testów nowego modułu. Nie uruchomiono istniejących
testów części 3 z powodu braku pytest i networkx w dostępnym środowisku.

### Wnioski i ograniczenia

Potwierdzono poprawne ustanawianie sekretu na prawdziwym backendzie i
działanie zaszumionego kanału zgodnie z oczekiwanym rozkładem.
To nie jest replikacja liczby 2400 zapytań: 20 000 obserwacji służyło
kalibracji symulatora, nie odzyskaniu klucza. Dodatkowy eksperyment z
kontrolowanym zaburzeniem opisano w [raporcie rozszerzenia](part1-decoder-lab.md). Symulacja nie pozwala
wnioskować o wycieku z OpenSSL lub bezpieczeństwie konkretnego urządzenia.
Porównanie z wynikami publikacji wymagałoby oddzielnego eksperymentu
z jej pełnymi założeniami; obecny projekt ma charakter symulacyjny.

## 7. Propozycja własnej części prezentacji (3 slajdy)

1. **ML-KEM i miejsce potencjalnego wycieku** — schemat KeyGen → Encaps →
   Decaps; obie strony uzyskują K, wewnętrzna kontrola nie jest publiczną
   flagą błędu. Parametry wariantu 512: n=256, k=2, q=3329.
2. **Model wyroczni DF** — schemat B → XOR E → Y, macierz P(Y|B);
   dla ρ=0.95 szum to 5%, ale naturalny błąd ML-KEM jest nieporównanie
   rzadszy. Wyrocznia modeluje obserwację z kanału bocznego.
3. **Wyniki i przekazanie do następnych modułów** — 23 testy zaliczone,
   9/9 poprawnych uzgodnień sekretu, 94.945% trafności przy ρ=0.95,
   95% CI [94.633%, 95.240%]. Interfejs zwraca zaszumiony bit.
   Wynik autorów (~2400) pozostaje punktem odniesienia, nie wynikiem
   naszego testu.

## Literatura

1. Q. Guo, D. Nabokov, T. Johansson, *Unlocking the True Potential of
   Decryption Failure Oracles: A Hybrid Adaptive-LDPC Attack on ML-KEM
   Using Imperfect Oracles*, 35th USENIX Security Symposium, 2026,
   s. 2405–2423. [Strona publikacji](https://www.usenix.org/conference/usenixsecurity26/presentation/guo-qian),
   [preprint, Tabela 1 i §2–3](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf).
2. NIST, *Module-Lattice-Based Key-Encapsulation Mechanism Standard*,
   FIPS 203, 2024. [DOI](https://doi.org/10.6028/NIST.FIPS.203),
   [PDF](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf).
3. OpenSSL 3.5, [EVP_PKEY-ML-KEM](https://docs.openssl.org/3.5/man7/EVP_PKEY-ML-KEM/).
4. OpenSSL 3.5, [openssl-pkeyutl](https://docs.openssl.org/3.5/man1/openssl-pkeyutl/).
