# Część 1 — rozszerzenie: kontrolowane błędy dekodowania

## Cel

Pierwsza wersja symulatora modelowała wyłącznie błąd klasyfikatora DF:
do funkcji observe należało przekazać prawdziwy bit B. Rozszerzenie wprowadza
osobne źródło syntetycznych błędów dekodowania. Bit B powstaje automatycznie,
a drugi, niezależny etap odpowiada za niedoskonałość wyroczni.

Zachowano prawdziwy ML-KEM (laboratorium OpenSSL) oraz pierwotny interfejs
binarnej wyroczni dla zespołu. Nowe laboratorium nie korzysta z klucza ani
z jakiegokolwiek rzeczywistego szyfrogramu. Nie jest implementacją odzyskiwania
klucza z publikacji.

## 1. Odniesienie do algorytmów standardu

W standardzie FIPS 203 [1, §4.2.1, równania 4.7–4.8] są zdefiniowane
operacje Compress i Decompress z zaokrąglaniem do najbliższej liczby
całkowitej (remisy w górę). Wiadomość składa się z 256 bitów na 32 bajtach.
Algorytm K-PKE.Encrypt (algorytm 14, wiersz 20) reprezentuje ją jako
wielomian poprzez Decompress₁(ByteDecode₁(m)). Następnie uczestniczy on
w obliczeniach kryptograficznych, które opisano w głównej dokumentacji.

W K-PKE.Decrypt (algorytm 15, wiersze 6–7) wynik odejmowania po
dekompresji komponentów szyfrogramu jest dekodowany przez
ByteEncode₁(Compress₁(w)). Niniejsze laboratorium implementuje dokładnie
te dwie operacje reprezentacji wiadomości, ale zamiast obliczać
rzeczywisty, zależny od klucza wielomian pośredni w, generuje jego
syntetyczny odpowiednik z niezależnym losowym zaburzeniem.

Nie należy utożsamiać tego modelu z implementacją kompletnych algorytmów
14–15 ani z procedurą budowania zapytań w §3.2–3.3 pracy Guo, Nabokova
i Johanssona [2]. Nie powstają tu szyfrogramy wybrane przez atakującego,
nie istnieje obserwowany klucz prywatny i nie ma fizycznego kanału bocznego.

## 2. Model i architektura

Wybieramy losowy tekst m (32 bajty), a następnie reprezentujemy jego bity
w porządku od najmłodszego bitu w każdym bajcie. Dla q=3329 kodowanie
pojedynczego bitu b_i ma postać:

    μ_i = round(q b_i / 2)

Zaokrąglanie jest realizowane całkowitoliczbowo, więc μ_i = 0 lub 1665.
Następnie na potrzeby laboratorium generujemy 256 niezależnych zaburzeń:

    R_i ~ Uniform({−A, −A+1, …, A})
    w_i = (μ_i + R_i) mod q

A to parametr eksperymentu, nie poziom błędu klasyfikacji. Rozkład
jednostajny zaburzeń jest przyjętą metodą kontrolowanego testowania
dekodera przy różnej wielkości błędu, a nie tym samym rozkładem, który
powstaje podczas rzeczywistej kryptograficznej dekapsulacji.

Zdekodowane bity i tekst wyznaczamy poprzez Compress₁ i ByteEncode₁.
Implementacja nie używa liczb zmiennoprzecinkowych dla zaokrąglania.

    H = liczba różniących się bitów między m i m′
    B = 1, gdy m′ ≠ m, w przeciwnym razie 0
    E ~ Bernoulli(1−ρ)
    Y = B XOR E

E jest niezależny od bitów wiadomości oraz jej zaburzeń. Zgodnie z
konwencją części 1 i modelem niedoskonałej wyroczni [2, §3.1], Y=1
oznacza zgłoszenie niepowodzenia.

Przebieg:

    losowy tekst (32 B)
          ↓
    kodowanie FIPS 203 → 256 współczynników
          ↓ + niezależny szum syntetyczny (R)
    dekodowanie FIPS 203 → tekst m′
          ↓ porównanie z tekstem m
    B ──→ kanał XOR E ──→ Y

Wyrocznia klienta zwraca Y; H i B są używane wyłącznie w diagnostyce
symulatora. Brak wejścia w postaci klucza lub szyfrogramu uniemożliwia
interpretowanie wyniku jako obserwacji rzeczywistej instancji ML-KEM.

## 3. Weryfikacja statystyczna

W opisanym modelu laboratoryjnym bity wiadomości są niezależne i jednakowo
prawdopodobne, a ich zaburzenia są niezależne. Można więc wyznaczyć
dokładne prawdopodobieństwo błędu pojedynczego bitu p_bit przez enumerację
całego rozkładu jednego zaburzenia oraz obu wartości bitu. Prawdopodobieństwo
błędu przynajmniej jednej z 256 pozycji wynosi

    p_msg = 1 − (1 − p_bit)^256.

Oczekiwane prawdopodobieństwo zgłoszenia błędu w tym samym eksperymencie:

    P(Y=1) = ρ p_msg + (1−ρ)(1−p_msg).

Wartości wyliczane są niezależnie od ścieżki symulacji w funkcji
expected_rates. Przedziały ufności Wilsona obliczane są dla częstości
błędów całych wiadomości oraz dla dokładności klasyfikacji – nie służą
do estymacji naturalnego prawdopodobieństwa awarii ML-KEM.

## 4. Wyniki eksperymentu

Ustawienia rzeczywistego uruchomienia:

- amplitudy: 0, 400, 831, 832, 834, 850, 1000;
- trafność: 100%, 95% i 80%;
- 2000 prób na kombinację, razem 42 000 syntetycznych obserwacji;
- ziarno dekodera: 42, ziarno wyroczni: 137;
- w obrębie amplitudy te same wiadomości i zaburzenia są używane przy
  wszystkich poziomach ρ. Użycie tego samego ziarna wyroczni daje również
  sparowane wyniki klasyfikacji; 42 000 obserwacji nie stanowi jednej
  niezależnej próby statystycznej.

Poniższy wycinek przedstawia wyniki dla ρ=95%.

| A | Błędne bity (emp.) | P(B=1), teoria | P(B=1), emp. | 95% CI P(B=1) | P(Y=1), emp. |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.000% | 0.000% | 0.000% | 0.000–0.192% | 4.700% |
| 400 | 0.000% | 0.000% | 0.000% | 0.000–0.192% | 4.700% |
| 831 | 0.000% | 0.000% | 0.000% | 0.000–0.192% | 4.700% |
| 832 | 0.029% | 7.401% | 7.050% | 6.008–8.256% | 11.150% |
| 834 | 0.266% | 49.901% | 49.300% | 47.112–51.490% | 49.000% |
| 850 | 2.178% | 99.612% | 99.600% | 99.213–99.797% | 94.900% |
| 1000 | 16.835% | 100.000%* | 100.000% | 99.808–100.000% | 95.300% |

*Wartość teoretyczna zaokrąglona do trzech miejsc po przecinku w procentach.

Przy każdej amplitudzie zarejestrowano dokładność wyroczni 95,300%
(95% CI 94,282–96,144%) z powodu parowania strumienia szumu E. Dla
ρ=100% uzyskano 100% (Y=B); przy ρ=80% – 80,850% przy każdej amplitudzie.
Wyniki są zgodne z przewidywaniami modelu. Pełne dane (łącznie z macierzą
pomyłek, częstościami bitowymi i wartościami teoretycznymi) znajdują się
w [part1-decoder-calibration.csv](part1-decoder-calibration.csv).

**Interpretacja:** pojedyncze błędy bitowe mogą znacząco zwiększyć
prawdopodobieństwo błędu całej wiadomości. W drugą stronę, wyrocznia może
raportować błąd, mimo że tekst został zdekodowany bezbłędnie. To pokazuje
różnicę pomiędzy niedoskonałością dekodowania a niedoskonałością klasyfikacji.

## 5. Weryfikacja implementacji

Wszystkie 23 metody testowe części 1 przeszły pomyślnie. Nowe dziesięć
testów obejmuje m.in. kompletność dekodowania, kolejność bitów, wszystkie
3329 reszt mod q, niezmienniczość modulo, poprawne odrzucanie niepoprawnego
wejścia, automatyczne wyznaczenie B, niezależność strumieni losowych,
zachowanie idealnej wyroczni, zgodność z wartościami teoretycznymi oraz
rozliczenie macierzy pomyłek.

Środowisko testowe: Python 3.12.16; stare testy ML-KEM używają OpenSSL.
Wynik testów jest zapisany w [part1-test-run.txt](part1-test-run.txt).

Uruchamianie:

```powershell
python -m unittest discover -s tests/mlkem_oracle -v
python -m examples.decoder_benchmark
```

Krótki przebieg:

```powershell
python -m examples.decoder_benchmark --amplitudes 0 834 --accuracies 1 0.95 --trials 100
```

## 6. Kontrakt i granice integracji

Nowy interfejs do samodzielnych prób z automatycznym źródłem błędu:

```python
from mlkem_oracle import SyntheticDecoderOracle

oracle = SyntheticDecoderOracle(amplitude=834, accuracy=0.95,
                                decoder_seed=42, oracle_seed=137)
y = oracle.query()
assert y in (0, 1)
assert oracle.queries == 1
```

Klient dostaje wyłącznie pojedynczy bit Y i może odczytać z konfiguracji
trafność oraz licznik zapytań. Metoda diagnostic_trial() służy wyłącznie
do kalibracji lokalnego eksperymentu: zwraca również prawdziwe B i H.
Pierwotna klasa SimulatedDFOracle pozostaje dostępna dla zespołu, który
testuje strategię adaptacyjną oraz BP na syntetycznych etykietach.
Nowy dekoder nie udostępnia obserwacji zależnych od wspólnego ukrytego
klucza i nie zastępuje eksperymentu BP na grafie czynnikowym.

## 7. Wniosek naukowy i ograniczenia

Rozszerzenie eliminuje wcześniejsze wymaganie ręcznego przekazywania bitu
błędu dla eksperymentu dekodera i opiera reprezentację tekstu na
standardzie FIPS 203. Wiernie modeluje definicję zdarzenia DF (różny
tekst odniesienia i tekst zdekodowany) oraz symetryczny szum obserwacji,
lecz nie rozkład rzeczywistego resztowego szumu K-PKE. Prawdziwy
ML-KEM pozostaje osobnym, pełnym backendem OpenSSL do uczciwego
ustanawiania klucza. Model dekodera nie udaje rzeczywistej wyroczni
ML-KEM, a wyniki nie potwierdzają odzyskania klucza po około 2400
wywołaniach; ten wynik pozostaje odniesieniem do Tabeli 1 publikacji [2].

## Źródła

1. NIST, FIPS 203: *Module-Lattice-Based Key-Encapsulation Mechanism
   Standard*, 2024, §4.2.1, §5.2–5.3, algorytmy 14–15.
   [DOI](https://doi.org/10.6028/NIST.FIPS.203),
   [PDF](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf).
2. Q. Guo, D. Nabokov, T. Johansson, *Unlocking the True Potential of
   Decryption Failure Oracles: A Hybrid Adaptive-LDPC Attack on ML-KEM
   Using Imperfect Oracles*, USENIX Security 2026, Tabela 1, §2–3.
   [Strona publikacji](https://www.usenix.org/conference/usenixsecurity26/presentation/guo-qian),
   [PDF](https://www.usenix.org/system/files/conference/usenixsecurity26/sec26_prepub_guo-qian.pdf).
