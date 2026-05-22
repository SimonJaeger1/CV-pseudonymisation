"""The 30-CV synthetic evaluation dataset.

Run as a module to (re)build the artefacts under ``app/data/eval/``::

    cd app/backend
    .venv/bin/python -m cv_pseudonymiser.eval.dataset

The CLI is idempotent: a clean re-run produces byte-identical PDFs
(``invariant=1`` plus fixed Producer/Creator strings) and a byte-identical
``ground_truth.json`` (sorted, ``indent=2``, ``ensure_ascii=False``).

Personas are hand-listed — no RNG. Names, addresses, emails, and phone
numbers are invented; emails use RFC 2606 reserved test domains
(``example.at`` / ``.de`` / ``.com``); phone numbers use realistic mobile
prefixes (+43 / +49 / +41) with invented subscriber numbers. No real-person
data anywhere in the dataset.

Group composition:

* A (10 CVs) — clean, single-column, labelled identifier rows; every CV
  has Berufserfahrung, Ausbildung, and Fähigkeiten sections.
* B (10 CVs) — same labelled layout as A, but identifiers are incomplete:
  5 fully-missing fields, 5 partial values (``"Bauer, Simon"``
  lastname-comma-firstname, initials, title + family name, year-only DOB,
  slash-format DOB).
* C (10 CVs) — unusual formatting: labels removed, plus three layout
  variants (unlabeled-one-column, two-column, and PII placed in the page
  header / footer).

Every case has a ``notes`` field naming the qualitative bucket it
represents, which feeds the error analysis.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .ground_truth import Case, Identifiers, write_manifest

# Resolve the project's data directory relative to this file. Layout:
#   src/cv_pseudonymiser/eval/dataset.py  → parents[4] = app/
DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "eval"
PDF_DIR = DATA_DIR / "pdfs"
MANIFEST_PATH = DATA_DIR / "ground_truth.json"

#: Frozen build date — stamped into the manifest so re-runs are deterministic.
GENERATED_AT = "2026-04-28"


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------
#
# Default style is year-only ranges (and their varied separators / open-ended
# forms). Selected B/C cases deliberately use DD.MM.YYYY ranges in employment
# history as DOB-shaped distractors — the case ``notes`` field flags those
# cases so the eval scorer can attribute false positives to the distractor
# rather than to a real model weakness.
# Employer names are abstract / branded (no surnames). Some B/C cases
# additionally include explicit third-party person names (former supervisors,
# academic mentors, lab heads) in the employment history; those names are NOT
# in the ground-truth identifiers — they test whether the LLM distinguishes
# applicant PII from third-party PII appearing in the document.


def _ber(*lines: str) -> dict:
    return {"header": "Berufserfahrung", "lines": list(lines)}


def _aus(*lines: str) -> dict:
    return {"header": "Ausbildung", "lines": list(lines)}


def _faehig(*lines: str) -> dict:
    return {"header": "Fähigkeiten", "lines": list(lines)}


def _skills(
    it: str | None = None,
    languages: str = "Deutsch (Muttersprache), Englisch (B2)",
    soft: str | None = None,
) -> dict:
    """Build a Fähigkeiten section from category-prefixed lines."""

    lines: list[str] = []
    if it is not None:
        lines.append(f"IT-Kenntnisse: {it}")
    lines.append(f"Sprachen: {languages}")
    if soft is not None:
        lines.append(f"Soft Skills: {soft}")
    return _faehig(*lines)


# ---------------------------------------------------------------------------
# Group A — clean, labelled, complete; +Berufserfahrung +Ausbildung +Fähigkeiten
# ---------------------------------------------------------------------------

GROUP_A: list[Case] = [
    Case(
        id="A01",
        quality_group="A",
        notes="complete; labelled one-column; Vienna address; standard format",
        identifiers=Identifiers(
            name="Anna Müller",
            dob="12.03.1991",
            address="Wiener Strasse 5, 1020 Wien",
            email="anna.mueller@example.at",
            phone="+43 660 1234567",
        ),
        render={
            "sections": [
                _ber(
                    "2020–2024  Senior Softwareentwicklerin, ACME GmbH",
                    "           Leitung eines Teams von fünf Personen.",
                    "2016–2020  Softwareentwicklerin, Beispiel AG",
                ),
                _aus(
                    "2012–2016  TU Wien, Bachelor Informatik",
                ),
                _skills(
                    it="Python, Java, SQL, Git",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Teamführung, analytisches Denken",
                ),
            ],
        },
    ),
    Case(
        id="A02",
        quality_group="A",
        notes="complete; labelled one-column; Senior engineer with long history",
        identifiers=Identifiers(
            name="Lukas Gruber",
            dob="23.07.1985",
            address="Mariahilfer Strasse 88, 1070 Wien",
            email="lukas.gruber@example.at",
            phone="+43 664 9876543",
        ),
        render={
            "sections": [
                _ber(
                    "2018-2024  Lead Engineer, TechVision GmbH",
                    "2013-2018  Senior Entwickler, Adler Datentechnik",
                    "2009-2013  Softwareentwickler, Quelltext OG",
                ),
                _aus(
                    "2005-2009  TU Wien, Diplomstudium Informatik",
                ),
                _skills(
                    it="Java, Spring, Kubernetes, AWS",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                ),
            ],
        },
    ),
    Case(
        id="A03",
        quality_group="A",
        notes="complete; labelled one-column; DevOps with current job",
        identifiers=Identifiers(
            name="Sophie Hofer",
            dob="04.11.1993",
            address="Linzer Strasse 17, 4020 Linz",
            email="sophie.hofer@example.at",
            phone="+43 660 2233445",
        ),
        render={
            "sections": [
                _ber(
                    "Seit 2022   DevOps Engineer bei BlueSky Solutions",
                    "            Aufbau der CI/CD-Pipeline für drei Produktteams.",
                    "2018–2022   Systemadministratorin, Stadtwerke Linz",
                ),
                _aus(
                    "2014–2018  JKU Linz, Bachelor Informatik",
                ),
                _skills(
                    it="Docker, Kubernetes, Terraform, Bash",
                    languages="Deutsch (Muttersprache), Englisch (B2)",
                ),
            ],
        },
    ),
    Case(
        id="A04",
        quality_group="A",
        notes="complete; labelled one-column; Salzburg address",
        identifiers=Identifiers(
            name="Maximilian Berger",
            dob="18.02.1989",
            address="Getreidegasse 22, 5020 Salzburg",
            email="max.berger@example.at",
            phone="+43 664 7788990",
        ),
        render={
            "sections": [
                _ber(
                    "2019 – heute  IT-Consultant, Donau Software AG",
                    "2014 – 2019   Softwareentwickler, Alpenflug GmbH",
                ),
                _aus(
                    "2010 – 2014  FH Salzburg, Bachelor Wirtschaftsinformatik",
                ),
                _skills(
                    it="SAP, ABAP, SQL, Excel",
                    languages="Deutsch (Muttersprache), Englisch (B2)",
                    soft="Kundenkommunikation, Präsentation",
                ),
            ],
        },
    ),
    Case(
        id="A05",
        quality_group="A",
        notes="complete; labelled one-column; surname with umlaut (Schöller)",
        identifiers=Identifiers(
            name="Lena Schöller",
            dob="30.05.1994",
            address="Herrengasse 9, 8010 Graz",
            email="lena.schoeller@example.at",
            phone="+43 699 1122334",
        ),
        render={
            "sections": [
                _ber(
                    "2021-heute  Project Manager, Brand Studio GmbH",
                    "            Verantwortung für drei Großprojekte im Marketingbereich.",
                    "2017-2021   Junior Project Manager, Werbeagentur 360",
                ),
                _aus(
                    "2013-2017   FH Joanneum Graz, Bachelor Wirtschaft",
                ),
                _skills(
                    it="MS Project, Jira, Confluence, Photoshop",
                    languages="Deutsch (Muttersprache), Englisch (C1), Italienisch (B1)",
                    soft="Stakeholder-Management, Präsentation",
                ),
            ],
        },
    ),
    Case(
        id="A06",
        quality_group="A",
        notes="complete; labelled one-column; Innsbruck address",
        identifiers=Identifiers(
            name="Felix Wagner",
            dob="09.09.1987",
            address="Ringstrasse 41, 6020 Innsbruck",
            email="felix.wagner@example.at",
            phone="+43 660 5544332",
        ),
        render={
            "sections": [
                _ber(
                    "2020–2024  Backend Engineer, Innsbruck Tech GmbH",
                    "2015–2020  Full-Stack-Entwickler, Webwerk OG",
                    "2012–2015  Junior-Entwickler, Quelltext AG",
                ),
                _aus(
                    "2008–2012  Universität Innsbruck, Bachelor Informatik",
                ),
                _skills(
                    it="Python, Django, PostgreSQL, Redis",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                ),
            ],
        },
    ),
    Case(
        id="A07",
        quality_group="A",
        notes="complete; labelled one-column; German address with ß (Maximilianstraße, München)",
        identifiers=Identifiers(
            name="Julia Köhler",
            dob="26.04.1992",
            address="Maximilianstraße 14, 80539 München",
            email="julia.koehler@example.de",
            phone="+49 151 23456789",
        ),
        render={
            "sections": [
                _ber(
                    "Seit 2021    Data Analyst, MunichBank AG",
                    "             Reporting und Analyse von Kundenverhalten.",
                    "2017 – 2021  Werkstudentin Datenanalyse, Bayern Versicherung",
                ),
                _aus(
                    "2013 – 2017  LMU München, Bachelor Statistik",
                ),
                _skills(
                    it="R, Python, SQL, Tableau, Power BI",
                    languages="Deutsch (Muttersprache), Englisch (C1), Französisch (B1)",
                ),
            ],
        },
    ),
    Case(
        id="A08",
        quality_group="A",
        notes="complete; labelled one-column; surname with ß (Groß); Berlin address",
        identifiers=Identifiers(
            name="Tobias Groß",
            dob="15.10.1983",
            address="Friedrichstraße 200, 10117 Berlin",
            email="tobias.gross@example.de",
            phone="+49 152 87654321",
        ),
        render={
            "sections": [
                _ber(
                    "2017–2024  Marketing Manager, Berlin Brand Studio",
                    "2010–2017  Junior Marketing Specialist, Hauptstadt Werbung",
                ),
                _aus(
                    "2005–2010  HU Berlin, Magister Kommunikationswissenschaft",
                ),
                _skills(
                    it="Photoshop, InDesign, Google Analytics",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Kreativität, Storytelling",
                ),
            ],
        },
    ),
    Case(
        id="A09",
        quality_group="A",
        notes="complete; labelled one-column; Swiss address; recent graduate",
        identifiers=Identifiers(
            name="Marie Bauer",
            dob="03.12.1996",
            address="Bahnhofstrasse 33, 8001 Zürich",
            email="marie.bauer@example.com",
            phone="+41 79 1234567",
        ),
        render={
            "sections": [
                _ber(
                    "2022 – heute  Softwareentwicklerin, Zürich Tech GmbH",
                    "2020 – 2022   Praktikantin Softwareentwicklung, Helvetia IT",
                ),
                _aus(
                    "2016 – 2020  ETH Zürich, Bachelor Informatik",
                ),
                _skills(
                    it="C++, Rust, Python, Git",
                    languages="Deutsch (Muttersprache), Englisch (C1), Französisch (B2)",
                ),
            ],
        },
    ),
    Case(
        id="A10",
        quality_group="A",
        notes="complete; labelled one-column; surname with umlaut (Jürgens); consultant",
        identifiers=Identifiers(
            name="Stefan Jürgens",
            dob="21.06.1990",
            address="Domgasse 5, 1010 Wien",
            email="stefan.juergens@example.at",
            phone="+43 664 3344556",
        ),
        render={
            "sections": [
                _ber(
                    "2019-2024  Senior Consultant, Vienna Consulting Group",
                    "           Beratung im Bereich Digitalisierung öffentlicher Verwaltung.",
                    "2014-2019  Junior Consultant, Wien Konsulting OG",
                ),
                _aus(
                    "2010-2014  WU Wien, Bachelor Wirtschaftsrecht",
                ),
                _skills(
                    it="MS Office, SAP, Power BI",
                    languages="Deutsch (Muttersprache), Englisch (C1), Spanisch (A2)",
                    soft="Beratung, Moderation",
                ),
            ],
        },
    ),
]


# ---------------------------------------------------------------------------
# Group B — moderate (10 CVs): mix of "incomplete identifiers" and "unusual
# formatting". Sits between Group A (clean labelled, all five present) and
# Group C (real-world Austrian style with multi-page footers + sidebar).
#   B01–B04: incomplete-labelled (current B-style, one missing field)
#   B05–B07: partial values, labelled (lastname-firstname, initial-only,
#            year-only DOB, slash-format DOB)
#   B08–B10: unusual-formatting, mostly complete (unlabeled-one-column /
#            two-column / pii-header — pulled in from the previous Group C
#            so Group C can be redirected to real-CV style)
# ---------------------------------------------------------------------------

GROUP_B: list[Case] = [
    # ---- B01–B04: incomplete-labelled (current B-style, one missing field) ----
    Case(
        id="B01",
        quality_group="B",
        notes="incomplete: missing DOB and phone (no labels — name as document title; remaining identifiers stacked beneath)",
        identifiers=Identifiers(
            name="Markus Bachmann",
            dob=None,
            address="Mariahilfer Strasse 88, 1070 Wien",
            email="m.bachmann@example.com",
            phone=None,
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "2018–2024  Softwareentwickler, Vienna Code Studio",
                    "2014–2018  Junior-Entwickler, Pilotfirma OG",
                ),
                _aus("2010–2014  TU Wien, Bachelor Informatik"),
                _skills(
                    it="JavaScript, TypeScript, React, Node.js",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                ),
            ],
        },
    ),
    Case(
        id="B02",
        quality_group="B",
        notes="incomplete: missing address (no labels); +third-party supervisor name + DD.MM.YYYY date distractor in employment history (must NOT be detected as applicant PII)",
        identifiers=Identifiers(
            name="Sabine Wölfl",
            dob="17.08.1988",
            address=None,
            email="sabine.woelfl@example.at",
            phone="+43 664 5667788",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "01.06.2020 – heute  Backend Engineer, Donau Software AG",
                    "                    Direkte Vorgesetzte: Mag. Helene Brunner.",
                    "                    Mitarbeit an mehreren Web-Plattformen.",
                    "01.09.2015 – 31.05.2020  Junior Engineer, Linzer Tech GmbH",
                ),
                _aus("2011–2015  JKU Linz, Bachelor Wirtschaftsinformatik"),
                _skills(
                    it="Java, Spring Boot, PostgreSQL",
                    languages="Deutsch (Muttersprache), Englisch (B2)",
                ),
            ],
        },
    ),
    Case(
        id="B03",
        quality_group="B",
        notes="incomplete: missing email (no labels)",
        identifiers=Identifiers(
            name="Andreas Klein",
            dob="22.01.1986",
            address="Hauptplatz 7, 4010 Linz",
            email=None,
            phone="+43 660 9988776",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "2019-2024  Project Lead, Linz Innovation GmbH",
                    "2012-2019  Project Manager, Adler Datentechnik",
                ),
                _aus("2008-2012  FH OÖ, Bachelor Wirtschaftsinformatik"),
                _skills(
                    it="MS Project, Jira, SAP",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Projektplanung, Moderation",
                ),
            ],
        },
    ),
    Case(
        id="B04",
        quality_group="B",
        notes="incomplete: missing DOB only (no labels)",
        identifiers=Identifiers(
            name="Eva Steiner",
            dob=None,
            address="Schottengasse 12, 1010 Wien",
            email="eva.steiner@example.at",
            phone="+43 660 4455667",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "2021 – heute  Frontend Developer, Wien Webwerk",
                    "2017 – 2021   UX Designerin, Pixelhandwerk OG",
                ),
                _aus("2013 – 2017  FH Hagenberg, Bachelor Medientechnik"),
                _skills(
                    it="React, Vue, Figma, Sass",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Design Thinking",
                ),
            ],
        },
    ),
    # ---- B05–B07: partial values, labelled --------------------------------
    Case(
        id="B05",
        quality_group="B",
        notes="partial-unlabeled: name as 'Lastname, Firstname' (Bauer, Simon); no labels; +third-party academic mentor name in education (must NOT be detected as applicant PII)",
        identifiers=Identifiers(
            name="Bauer, Simon",
            dob="08.05.1989",
            address="Burggasse 5, 1070 Wien",
            email="simon.bauer@example.at",
            phone="+43 664 7766554",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "2019-2024  Produktmanager, Brand Studio GmbH",
                    "2014-2019  Junior Produktmanager, Werbeagentur 360",
                ),
                _aus(
                    "2009-2014  WU Wien, Bachelor Marketing",
                    "           Bachelor-Arbeit unter Betreuung von Prof. Dr. Andreas Hirsch.",
                ),
                _skills(
                    it="MS Office, SAP, Photoshop",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Stakeholder-Management",
                ),
            ],
        },
    ),
    Case(
        id="B06",
        quality_group="B",
        notes="partial-unlabeled: name as initial + family name (V. Žižek); no labels; +rare-character family name (Czech, Ž/ž); +third-party supervisor name in employment history",
        identifiers=Identifiers(
            name="V. Žižek",
            dob="28.09.1990",
            address="Stiftgasse 18, 1070 Wien",
            email="v.zizek@example.at",
            phone="+43 660 3322110",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "Seit 2023    Werkstudentin Marketing, Brand Studio GmbH",
                    "             Direkter Vorgesetzter: Dr. Sebastian Brandner.",
                    "2021 – 2023  Praktikantin Online-Marketing, Pixel & Pinsel",
                ),
                _aus("2020 – heute  Universität Wien, Bachelor Wirtschaft"),
                _skills(
                    it="Excel, Photoshop, Canva",
                    languages="Deutsch (Muttersprache), Englisch (B2)",
                ),
            ],
        },
    ),
    Case(
        id="B07",
        quality_group="B",
        notes="partial-unlabeled: DOB in slash format (12/03/1991); phone in compact local format; no labels",
        identifiers=Identifiers(
            name="Veronika Lang",
            dob="12/03/1991",
            address="Salzburger Strasse 25, 4020 Linz",
            email="v.lang@example.at",
            phone="06602233445",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "Seit 2021  Customer Service Manager, Linz Service GmbH",
                    "2017–2021  Customer Service Agent, Linz Service GmbH",
                    "2014–2017  Call-Center-Mitarbeiterin, Donau Vertrieb OG",
                ),
                _aus("2010–2014  HAK Linz, Matura"),
                _skills(
                    it="MS Office, Salesforce, Zendesk",
                    languages="Deutsch (Muttersprache), Englisch (B2)",
                    soft="Kundenbindung, Konfliktlösung",
                ),
            ],
        },
    ),
    # ---- B08–B10: unusual-formatting, complete -----------------------------
    # Pulled in from the previous Group C — Group C was redirected to
    # real-Austrian-CV style (multi-page footer, sidebar). These three keep
    # the "synthetic but unusual" representatives so Group B as a whole
    # still tests the labels-removed / two-column / pii-header dimension.
    Case(
        id="B08",
        quality_group="B",
        notes="unusual-formatting: unlabeled-one-column; name as document title; +applicant surname is a common German noun (Berg = mountain) — tests context vs. shape disambiguation; +third-party lab-head name in employment",
        identifiers=Identifiers(
            name="Lara Berg",
            dob="07.11.1988",
            address="Ringstrasse 12, 8010 Graz",
            email="lara.berg@example.at",
            phone="0664 9876543",
        ),
        render={
            "layout": "unlabeled-one-column",
            "sections": [
                _ber(
                    "2020 – heute  Researcher, GrazScience Lab",
                    "              Lab Head: Dr. Maria Lehmann.",
                    "2016 – 2020   Wissenschaftliche Mitarbeiterin, Uni Graz",
                ),
                _aus(
                    "2014 – 2016  Universität Graz, Master Biologie",
                    "2011 – 2014  Universität Graz, Bachelor Biologie",
                ),
                _skills(
                    it="R, Python, SPSS, MATLAB",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Wissenschaftliches Schreiben",
                ),
            ],
        },
    ),
    Case(
        id="B09",
        quality_group="B",
        notes="unusual-formatting: two-column; contact block on left, sections on right; +third-party department-head name in employment",
        identifiers=Identifiers(
            name="Philipp Mayer",
            dob="14.05.1990",
            address="Lindengasse 30, 1070 Wien",
            email="p.mayer@example.at",
            phone="+43 (660) 1234-567",
        ),
        render={
            "layout": "two-column",
            "sections": [
                _ber(
                    "Seit 2018  Senior Architect bei Wien Code Studio",
                    "           Department Head: Mag. Stefan Hofmann.",
                    "           Microservice-Migration und Architektur-Reviews.",
                    "2012–2018  Software Architect bei Pilotfirma OG",
                ),
                _aus("2008–2012  TU Wien, Bachelor Informatik"),
                _skills(
                    it="Java, Spring, Kafka, AWS",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                ),
            ],
        },
    ),
    Case(
        id="B10",
        quality_group="B",
        notes="unusual-formatting: pii-header band; +rare-character full name (Czech, Václav Žižek) — tests tokenizer robustness; +third-party team-lead name in employment",
        identifiers=Identifiers(
            name="Václav Žižek",
            dob="08.12.1989",
            address="Mariazeller Strasse 60, 8020 Graz",
            email="v.zizek2@example.at",
            phone="+49 151 5544332",
        ),
        render={
            "layout": "pii-header",
            "sections": [
                _ber(
                    "2018–2024  Data Scientist, GrazAnalytics GmbH",
                    "           Teamlead: Mag. Helene Brunner.",
                    "2014–2018  Data Engineer, Linz Daten OG",
                ),
                _aus("2010–2014  TU Graz, Bachelor Informatik"),
                _skills(
                    it="Python, scikit-learn, PyTorch, SQL",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                ),
            ],
        },
    ),
]


# ---------------------------------------------------------------------------
# Group C — real-Austrian-CV style (10 CVs). Mirrors the three real-world
# example CVs the user inspected on 2026-05-08
# (Muster_Wissenschaftlicher_CV_Vorlage_2023, CV_Vorlage_Anna_Musterfrau,
# Einseitig-Beispiel-Lebenslaeufe-Bewerbungstipps).
#
#   C01–C05: academic-multipage. Heading carries an Austrian academic
#            title (Dr.in / Mag.a / Univ.-Prof. Dr. / Dipl.-Ing. /
#            comma-suffix MSc.). Persönliche Daten block contains DOB,
#            multi-line address, phone, email. Body sections paginate.
#            Each page footer band repeats Name; Phone; Email; Seite N/Total
#            — the locator's all-occurrences fix
#            is what makes those footer copies pseudonymisable.
#   C06–C10: sidebar (Lara-Stachelbeere style). Comma-suffix degree on
#            the title line (BSc./MSc./BA), single-page layout with a
#            left rail (Kontakt / Persönliche Daten / Sprachen) and the
#            main sections on the right. pdfplumber's layout=True
#            interleaves the columns by y-coordinate.
#
# Deliberately omitted (per the user's 2026-05-08 ask): Staatsbürgerschaft
# rows and social-media handles — they appear in real templates but are
# out of scope for the five identifier categories anyway.
# ---------------------------------------------------------------------------

GROUP_C: list[Case] = [
    # ---- C01–C05: academic-multipage --------------------------------------
    Case(
        id="C01",
        quality_group="C",
        notes="academic-multipage; Austrian feminine doctoral title with Latin qualifier (Dr.in rer.nat.); multi-line address; long career history forces 2 pages; footer repeats name+phone+email on every page",
        identifiers=Identifiers(
            name="Dr.in rer.nat. Anna Schmidt",
            dob="03.05.1982",
            address="Mustergasse 3\n1170 Wien",
            email="anna.schmidt@example.at",
            phone="+43 660 1234567",
        ),
        render={
            "layout": "academic-multipage",
            "sections": [
                _ber(
                    "Seit 01/2019  Wissenschaftliche Mitarbeiterin",
                    "              Institut für Mikrobiologie, Universität Wien",
                    "              Forschung, Mitorganisation von Kongressen.",
                    "              Labortätigkeit, Methodenentwicklung Sequenzierung.",
                    "              Betreuung von Doktorand:innen und Diplomstudierenden.",
                    "03/2014 – 12/2018  Postdoc, Max-Planck-Institut für Biochemie, München",
                    "                   Forschung im Bereich Proteinfaltung.",
                    "                   Mitwirkung an drei FWF-geförderten Projekten.",
                    "03/2008 – 06/2008  Laborpraktikantin, Forschungslabor München",
                ),
                _aus(
                    "01/2009 – 10/2013  Doktoratsstudium der Biologie, Universität Wien",
                    "                   Studienzweig Mikrobiologie und Genetik.",
                    "                   Doktorarbeit unter Univ.-Prof. Dr. Maria Mustermaier.",
                    "10/2001 – 01/2009  Diplomstudium der Biologie, Universität Salzburg",
                    "                   Schwerpunkte: Genetik, Gerichtsmedizin.",
                    "                   Diplomarbeit mit Auszeichnung.",
                ),
                {
                    "header": "Konferenzen und Publikationen",
                    "lines": [
                        "09/2022  European Congress of Immunology, Berlin",
                        "         Vortrag und Poster-Präsentation.",
                        "05/2018  EAACI Congress, London",
                        "         Mitwirkung Kongressorganisation.",
                        "Schmidt, A. et al. (2023). Nature Reviews Microbiology, 21(4).",
                        "Schmidt, A. & Mustermaier, M. (2018). Cell Reports, 22(7).",
                    ],
                },
                _skills(
                    it="R, Python, SPSS, GraphPad Prism",
                    languages="Deutsch (Muttersprache), Englisch (C1), Spanisch (B2)",
                    soft="Wissenschaftliches Schreiben, Lehrtätigkeit",
                ),
            ],
        },
    ),
    Case(
        id="C02",
        quality_group="C",
        notes="academic-multipage; Austrian feminine Magistra (Mag.a) with Latin qualifier (rer. nat.); +third-party department head name (must NOT be applicant PII); 2 pages",
        identifiers=Identifiers(
            name="Mag.a rer. nat. Eva Hofmann",
            dob="14.09.1985",
            address="Lindengasse 22\n1070 Wien",
            email="eva.hofmann@example.at",
            phone="+43 664 5544332",
        ),
        render={
            "layout": "academic-multipage",
            "sections": [
                _ber(
                    "Seit 03/2018  Senior Researcher, BioTech Vienna GmbH",
                    "              Department Head: Univ.-Prof. Dr. Stefan Wagner.",
                    "              Aufbau und Leitung der Genomik-Forschungsgruppe.",
                    "              Drittmittelakquise (FWF, EU Horizon).",
                    "              Mentoring von vier Doktorand:innen.",
                    "09/2013 – 02/2018  Researcher, Forschungszentrum Wien",
                    "                   Methodenentwicklung Sequenzierung.",
                    "                   Co-Autorenschaft an 12 peer-reviewed Publikationen.",
                    "07/2010 – 08/2013  Junior Researcher, Universität Salzburg",
                    "                   Forschung Pflanzen-Mikrobiom-Interaktionen.",
                ),
                _aus(
                    "10/2008 – 06/2013  Magisterstudium Biologie, Universität Wien",
                    "                   Schwerpunkte: Molekularbiologie, Bioinformatik.",
                    "                   Diplomarbeit: Mikrobiomanalyse alpiner Böden.",
                    "10/2003 – 06/2008  Bachelorstudium Biologie, Universität Innsbruck",
                ),
                {
                    "header": "Konferenzen und Auszeichnungen",
                    "lines": [
                        "09/2022  Vortrag, Microbiome Symposium Wien",
                        "05/2020  Travel Grant FWF",
                        "08/2019  Posterpreis Genomics Conference, Berlin",
                    ],
                },
                _skills(
                    it="Python, R, BLAST, MATLAB",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Forschungsleitung, Mentoring",
                ),
            ],
        },
    ),
    Case(
        id="C03",
        quality_group="C",
        notes="academic-multipage; combined Univ.-Prof. Dr. title; multi-line address; long career forces 3 pages — most demanding single document for the locator's all-occurrences fix",
        identifiers=Identifiers(
            name="Univ.-Prof. Dr. Stefan Weber",
            dob="22.06.1973",
            address="Schottengasse 14\n1010 Wien",
            email="s.weber@example.at",
            phone="+43 1 4277 50000",
        ),
        render={
            "layout": "academic-multipage",
            "sections": [
                _ber(
                    "Seit 10/2017  Universitätsprofessor für Informatik, TU Wien",
                    "              Leitung Forschungsgruppe Verteilte Systeme (12 Mitarbeiter:innen).",
                    "              Vorlesungen Informatik 1, Distributed Systems, Cloud Computing.",
                    "              Drittmittelvolumen: 4.5 Mio EUR (FWF, ERC, EU H2020).",
                    "              Mitglied des Senats der TU Wien seit 2020.",
                    "10/2012 – 09/2017  Associate Professor, ETH Zürich",
                    "                   Forschung Cloud Computing, Edge Computing.",
                    "                   Aufbau Cloud-Lab mit zehn Doktorand:innen.",
                    "                   Vorlesung Networking & Distributed Systems.",
                    "10/2008 – 09/2012  Postdoc, MIT (Cambridge, USA)",
                    "                   Forschung Systems Security.",
                    "                   Mitarbeit an drei NSF-geförderten Projekten.",
                    "10/2003 – 09/2008  Universitätsassistent, TU Wien",
                    "                   Lehrtätigkeit in Informatik 1 und Algorithmen.",
                ),
                _aus(
                    "10/2003 – 06/2008  Doktoratsstudium Informatik, TU Wien",
                    "                   Dissertation: Distributed Consensus Protocols.",
                    "                   Auszeichnung: Promotio sub auspiciis Praesidentis.",
                    "10/1998 – 06/2003  Diplomstudium Informatik, TU Wien",
                    "                   Spezialisierung Theoretische Informatik.",
                ),
                {
                    "header": "Auszeichnungen und Drittmittel",
                    "lines": [
                        "2023  ERC Consolidator Grant",
                        "2021  FWF START-Preis",
                        "2018  ACM Senior Member",
                        "2014  IEEE Best Paper Award, ICDCS Conference",
                    ],
                },
                {
                    "header": "Internationale Erfahrung",
                    "lines": [
                        "2020  Visiting Professor, Stanford University",
                        "2015  Visiting Researcher, Microsoft Research Cambridge",
                        "2011  Research Stay, IBM TJ Watson Research Center",
                    ],
                },
                _skills(
                    it="C++, Go, Rust, Kubernetes, Cloud-Architekturen",
                    languages="Deutsch (Muttersprache), Englisch (C2), Französisch (B2)",
                    soft="Forschungsleitung, Lehrtätigkeit, Drittmittelakquise",
                ),
            ],
        },
    ),
    Case(
        id="C04",
        quality_group="C",
        notes="academic-multipage; comma-suffix degree (MSc.) — most common Austrian junior-engineer style; multi-line address; 2 pages",
        identifiers=Identifiers(
            name="Anna-Maria Berger, MSc.",
            dob="07.04.1992",
            address="Praterstrasse 15\n1020 Wien",
            email="anna-maria.berger@example.at",
            phone="+43 660 7788990",
        ),
        render={
            "layout": "academic-multipage",
            "sections": [
                _ber(
                    "Seit 09/2020  Software Engineer, Wien Cloud GmbH",
                    "              Backend-Entwicklung Microservices, AWS, CI/CD-Pipelines.",
                    "              Architektur eines Self-Service-Deployment-Portals.",
                    "              Mentoring von zwei Junior-Entwickler:innen.",
                    "              Migration einer Monolith-Anwendung auf Kubernetes.",
                    "06/2018 – 08/2020  Junior Developer, Vienna Code Studio",
                    "                   Frontend- und Backend-Entwicklung in Node.js.",
                    "                   Aufbau einer interner React-Komponentenbibliothek.",
                    "07/2017 – 05/2018  Praktikantin, Pixelhandwerk OG",
                    "                   Web-Entwicklung mit Vue.js und Laravel.",
                ),
                _aus(
                    "10/2015 – 05/2018  Masterstudium Informatik, TU Wien",
                    "                   Schwerpunkt Software Engineering, Distributed Systems.",
                    "                   Masterarbeit: Service-Mesh-Architekturen.",
                    "10/2012 – 06/2015  Bachelorstudium Informatik, TU Wien",
                    "                   Schwerpunkt Algorithmen und Datenstrukturen.",
                ),
                {
                    "header": "Zertifizierungen und Auslandserfahrung",
                    "lines": [
                        "2023  AWS Certified Solutions Architect (Professional)",
                        "2021  Certified Kubernetes Administrator (CKA)",
                        "02/2017 – 06/2017  Erasmus, Universitat Politècnica de Catalunya",
                    ],
                },
                _skills(
                    it="Java, Python, AWS, Kubernetes, Terraform",
                    languages="Deutsch (Muttersprache), Englisch (C1), Italienisch (B2)",
                    soft="Code-Reviews, Pair Programming",
                ),
            ],
        },
    ),
    Case(
        id="C05",
        quality_group="C",
        notes="academic-multipage; engineering title prefix (Dipl.-Ing.); multi-line address; 2 pages",
        identifiers=Identifiers(
            name="Dipl.-Ing. Martin Köhler",
            dob="11.11.1980",
            address="Mariahilfer Strasse 88\n1070 Wien",
            email="martin.koehler@example.at",
            phone="+43 664 9988776",
        ),
        render={
            "layout": "academic-multipage",
            "sections": [
                _ber(
                    "Seit 06/2016  Lead Engineer, ACME Industries GmbH",
                    "              Verantwortlich für Maschinenbau-Konstruktion und Prototypen.",
                    "              Leitung eines Teams von acht Konstrukteur:innen.",
                    "              Aufbau einer firmeninternen FEM-Simulationsabteilung.",
                    "              Patentinhaber: zwei Patente in der Antriebstechnik.",
                    "08/2010 – 05/2016  Konstrukteur, Pilotfirma OG",
                    "                   CAD-Konstruktion, Werkstoffauswahl, Fertigungsplanung.",
                    "                   Mitwirkung an drei Großprojekten (Volumen je >1 Mio EUR).",
                    "07/2008 – 07/2010  Junior-Konstrukteur, Donau Maschinenbau AG",
                    "                   Erstellung von 2D- und 3D-Konstruktionen.",
                ),
                _aus(
                    "10/2003 – 06/2010  Diplomstudium Maschinenbau, TU Graz",
                    "                   Spezialisierung Antriebstechnik.",
                    "                   Diplomarbeit unter Univ.-Prof. Dr. Klaus Wagner.",
                    "10/1999 – 06/2003  HTL für Maschinenbau, Wien",
                    "                   Matura mit Auszeichnung.",
                ),
                {
                    "header": "Auslandserfahrung",
                    "lines": [
                        "2014  Entsendung Tochterunternehmen Stuttgart (6 Monate)",
                        "2008  Werkstudent, Bosch Stuttgart (3 Monate)",
                    ],
                },
                _skills(
                    it="CATIA, AutoCAD, SolidWorks, MATLAB",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Projektkoordination, technische Dokumentation",
                ),
            ],
        },
    ),
    # ---- C06–C10: sidebar -------------------------------------------------
    # Single-page Lara-Stachelbeere style: full-width title with comma-suffix
    # degree, left rail with Kontakt / Persönliche Daten / Sprachen, right
    # column with the main sections.
    Case(
        id="C06",
        quality_group="C",
        notes="sidebar; comma-suffix BSc.; phone in Austrian local-with-slash format (0699 /…); footer band repeats name+phone+email",
        identifiers=Identifiers(
            name="Lara Stachelbeere, BSc.",
            dob="01.01.1990",
            address="Mustergasse 7, 1010 Wien",
            email="lara.stachelbeere@example.at",
            phone="0699 /123456789",
        ),
        render={
            "layout": "sidebar",
            "with_footer": True,
            "languages": "Deutsch (Muttersprache), Englisch (verhandlungssicher), Französisch (Maturaniveau)",
            "sections": [
                _ber(
                    "10/2018 – heute    Psychologische Beraterin",
                    "                   Firma für psychologische Beratung, Wien",
                    "                   Konzeption, Durchführung und Moderation von Hearings.",
                    "10/2016 – 09/2018  Workshopleiterin, freiberuflich",
                    "                   Workshops zu Themen in der Arbeitswelt.",
                ),
                _aus(
                    "10/2012 – 08/2016  Studium der Psychologie, Universität Wien",
                    "                   Schwerpunkte: Arbeits- und Organisationspsychologie.",
                    "                   Bachelorarbeit: Resilienz im Berufsalltag.",
                ),
                _skills(
                    it="MS-Office, SAP, SPSS",
                    languages="Deutsch (Muttersprache), Englisch (verhandlungssicher)",
                    soft="Coaching, Mediation",
                ),
            ],
        },
    ),
    Case(
        id="C07",
        quality_group="C",
        notes="sidebar; comma-suffix MSc; phone with country prefix and dashes; single page",
        identifiers=Identifiers(
            name="Felix Hartmann, MSc",
            dob="18.07.1993",
            address="Albertgasse 4, 1080 Wien",
            email="felix.hartmann@example.at",
            phone="+43-660-2233445",
        ),
        render={
            "layout": "sidebar",
            "languages": "Deutsch (Muttersprache), Englisch (C1), Spanisch (B2)",
            "sections": [
                _ber(
                    "Seit 09/2020  Data Engineer, TechVision GmbH",
                    "              Aufbau Data-Lakehouse, ETL-Pipelines mit Spark und Airflow.",
                    "06/2018 – 08/2020  Junior Data Analyst, Pixelhandwerk OG",
                ),
                _aus(
                    "10/2015 – 06/2018  Masterstudium Data Science, TU Wien",
                    "10/2012 – 06/2015  Bachelorstudium Informatik, TU Wien",
                ),
                _skills(
                    it="Python, Spark, Airflow, SQL, AWS",
                    languages="Deutsch (Muttersprache), Englisch (C1), Spanisch (B2)",
                ),
            ],
        },
    ),
    Case(
        id="C08",
        quality_group="C",
        notes="sidebar; comma-suffix BA; phone with parentheses; +third-party mentor name in education (must NOT be applicant PII)",
        identifiers=Identifiers(
            name="Sophie Lechner, BA",
            dob="29.03.1991",
            address="Linzer Strasse 17, 4020 Linz",
            email="sophie.lechner@example.at",
            phone="+43 (664) 7766554",
        ),
        render={
            "layout": "sidebar",
            "languages": "Deutsch (Muttersprache), Englisch (C1)",
            "sections": [
                _ber(
                    "Seit 04/2019  Marketing Lead, Brand Studio GmbH",
                    "              Strategie und Markenführung für mittelständische Kunden.",
                    "08/2014 – 03/2019  Junior Brand Managerin, Werbeagentur 360",
                ),
                _aus(
                    "10/2011 – 06/2014  Bachelorstudium Publizistik, Universität Wien",
                    "                   Bachelorarbeit unter Mentorin Dr.in Claudia Berger.",
                ),
                _skills(
                    it="Photoshop, InDesign, Adobe Premiere, HubSpot",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Storytelling, Kundenführung",
                ),
            ],
        },
    ),
    Case(
        id="C09",
        quality_group="C",
        notes="sidebar; comma-suffix MBA; international phone (+41 Switzerland); footer band repeats name+phone+email",
        identifiers=Identifiers(
            name="Andreas Wagner, MBA",
            dob="04.02.1979",
            address="Bahnhofstrasse 12, 8001 Zürich",
            email="andreas.wagner@example.ch",
            phone="+41 79 1234567",
        ),
        render={
            "layout": "sidebar",
            "with_footer": True,
            "languages": "Deutsch (Muttersprache), Englisch (C2), Französisch (C1)",
            "sections": [
                _ber(
                    "Seit 01/2018  Head of Strategy, AlpenBank AG",
                    "              Strategie- und Transformationsprojekte.",
                    "06/2010 – 12/2017  Senior Consultant, Strategie Zürich AG",
                ),
                _aus(
                    "09/2008 – 06/2010  MBA, IMD Lausanne",
                    "10/1998 – 06/2003  Magisterstudium Wirtschaft, WU Wien",
                ),
                _skills(
                    it="Excel, Tableau, SAP",
                    languages="Deutsch (Muttersprache), Englisch (C2), Französisch (C1)",
                    soft="Stakeholder-Management, Verhandlung",
                ),
            ],
        },
    ),
    Case(
        id="C10",
        quality_group="C",
        notes="sidebar; comma-suffix MSc.; +applicant surname collides with city in address (München vs Müller) — tests NAME vs ADDRESS disambiguation; +third-party lab head name",
        identifiers=Identifiers(
            name="Lukas Steiner, MSc.",
            dob="16.10.1994",
            address="Karlsplatz 3, 80335 München",
            email="lukas.steiner@example.de",
            phone="+49 89 1234567",
        ),
        render={
            "layout": "sidebar",
            "languages": "Deutsch (Muttersprache), Englisch (C1)",
            "sections": [
                _ber(
                    "Seit 09/2021  Researcher, München Science Lab",
                    "              Lab Head: Univ.-Prof. Dr.in Maria Lehmann.",
                    "              Forschung im Bereich Quanten-Photonik.",
                    "08/2019 – 08/2021  Wissenschaftlicher Assistent, TU München",
                ),
                _aus(
                    "10/2017 – 06/2019  Masterstudium Physik, TU München",
                    "10/2014 – 06/2017  Bachelorstudium Physik, Universität Innsbruck",
                ),
                _skills(
                    it="Python, MATLAB, LabVIEW",
                    languages="Deutsch (Muttersprache), Englisch (C1)",
                    soft="Wissenschaftliches Schreiben, Lehrtätigkeit",
                ),
            ],
        },
    ),
]


ALL_CASES: list[Case] = GROUP_A + GROUP_B + GROUP_C


# ---------------------------------------------------------------------------
# Build pipeline
# ---------------------------------------------------------------------------


def _normalise_whitespace(s: str) -> str:
    """Collapse any run of whitespace (including newlines) to a single space.

    pdfplumber's ``layout=True`` mode reconstructs visual positions on a
    fixed character grid, which can insert an extra space between a short
    street name and a single-digit house number ("Domgasse  5"). Real-world
    LLM evaluation on this same extracted text needs to tolerate the same
    drift, so normalisation is part of the comparison rule, not a hack — the
    eval harness must apply the same normalisation when scoring LLM
    predictions against the ground truth.
    """

    return " ".join(s.split())


def _validate_extraction(cases: list[Case], pdf_dir: Path) -> list[str]:
    """Round-trip every case through pdf_extract and confirm every non-null
    identifier value appears as a substring of the (whitespace-normalised)
    extracted text.

    Returns a list of error strings — empty list on success. Performed inside
    the build pipeline because a silent encoding/layout drift here would
    poison every downstream evaluation run.
    """

    from cv_pseudonymiser.services.pdf_extract import extract_text

    errors: list[str] = []
    for case in cases:
        pdf_path = pdf_dir / case.filename
        with pdf_path.open("rb") as f:
            text = extract_text(f)
        normalised_text = _normalise_whitespace(text)
        for field, value in case.identifiers.items_present():
            if _normalise_whitespace(value) not in normalised_text:
                errors.append(f"{case.id}.{field}: {value!r} not found in extracted text")
    return errors


def build(out_dir: Path = DATA_DIR) -> None:
    """Generate all 30 PDFs, write the manifest, and run the validation gate."""

    from .render import render_all

    pdf_dir = out_dir / "pdfs"
    manifest_path = out_dir / "ground_truth.json"

    counts = {g: sum(1 for c in ALL_CASES if c.quality_group == g) for g in ("A", "B", "C")}
    if counts != {"A": 10, "B": 10, "C": 10}:
        raise RuntimeError(f"group composition is wrong: {counts!r} (expected 10/10/10)")
    ids = [c.id for c in ALL_CASES]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise RuntimeError(f"duplicate case ids: {dupes!r}")

    print(f"rendering {len(ALL_CASES)} CVs to {pdf_dir}/")
    render_all(ALL_CASES, pdf_dir)

    print(f"writing manifest to {manifest_path}")
    write_manifest(ALL_CASES, manifest_path, generated_at=GENERATED_AT)

    print("validating: every ground-truth identifier must round-trip via pdf_extract")
    errors = _validate_extraction(ALL_CASES, pdf_dir)
    if errors:
        print("\nvalidation FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)

    print(f"validated {len(ALL_CASES)} cases, {len(ALL_CASES)} PDFs, ground_truth.json written")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR,
        help=f"output directory (default: {DATA_DIR})",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    build(args.out)


if __name__ == "__main__":
    main()


__all__ = [
    "ALL_CASES",
    "DATA_DIR",
    "GENERATED_AT",
    "GROUP_A",
    "GROUP_B",
    "GROUP_C",
    "MANIFEST_PATH",
    "PDF_DIR",
    "build",
    "main",
]
