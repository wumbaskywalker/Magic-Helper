# Database til billedgenkendelse af kort

`build_index.py` laver et "fingeraftryk" (256 tal) af hvert papirkort hos Scryfall med
modellen [mtg_card_identification_embeddings](https://huggingface.co/dhvazquez/mtg_card_identification_embeddings)
(MIT, Diego Vazquez). Appen laver samme fingeraftryk af kameraets billede og finder det
nærmeste kort. Det kører helt på telefonen.

Scriptet køres af `.github/workflows/pages.yml` på GitHubs servere (gratis i offentlige repos):

- **Push til main:** siden udgives, og den forrige database kopieres med uændret.
- **Mandag nat og "Run workflow":** nye kort fra Scryfall får fingeraftryk. Første gang
  tager det 1–2 timer, derefter få minutter. "Byg hele databasen forfra" regner alt ud igen.
- **Fejl:** siden udgives med den forrige database, og GitHub sender en mail.

Resultatet ligger på `https://wumbaskywalker.github.io/Magic-Helper/scan/`, og
`scan-test.html` er en testside, der bruger det.

Lokal test uden net: `python build_index.py --out /tmp/x/scan --bulk kort.json --model m.onnx --image-dir billeder/ --no-previous`
(billederne hedder `<nøgle>.jpg`, hvor nøglen er de første 16 tegn af sha1 af billedets URL).
