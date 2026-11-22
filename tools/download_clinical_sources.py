"""Скачивание публичных первоисточников без исполнения загруженного JavaScript.

Запуск: python tools/download_clinical_sources.py --download
Повторное построение каталога без сети: python tools/download_clinical_sources.py
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "research/sources/clinical_rules"
FOMIN_URL = "https://calculator.fomin-clinic.ru"
GUIDELINES = {
    'asrm_pcos_2023.pdf': 'https://integration.asrm.org/globalassets/_asrm/practice-guidance/practice-guidelines/pdf/recommendations_from_the_2023_int_evidence-based_guideline_on_pcos.pdf',
    'who_bmi.html': 'https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight',
    'pelvic_short_forms_2005.html': 'https://pubmed.ncbi.nlm.nih.gov/16021067/',
    'pisq12_original.pdf': 'https://www.patientreportedoutcomes.ca/files/2014/04/PISQ-12-SF-Rogers-20031.pdf',
    'pain_nrs_2001.html': 'https://pubmed.ncbi.nlm.nih.gov/11690728/',
    'wong_baker_instructions.html': 'https://wongbakerfaces.org/instructions-use/',
    'iarc_transformation_zone.html': 'https://screening.iarc.fr/atlascolpodetail.php?Index=10',
    'figo_fibroid_classification.html': 'https://www.figofibroids.org/leiomyoma-classification-systems',
    'tanner_1969.pdf': 'https://adc.bmj.com/content/archdischild/44/235/291.full.pdf',
    'nice_ng25_recommendations.pdf': 'https://www.nice.org.uk/guidance/ng25/resources/preterm-labour-and-birth-pdf-1837333576645',
    'pelvic_short_forms_original.pdf': 'https://www.patientreportedoutcomes.ca/files/2014/04/PFDI-20-PFIQ-7-Barber-20041.pdf',
    'shim_original_form.pdf': 'https://aua.com.au/wp-content/uploads/2016/03/AUA-SHIM-Quiz-A5.pdf',
    "ufs_qol_scoring_manual.pdf": "https://iris.uniroma1.it/retrieve/f07ed140-479b-4432-83a2-4be4af5e4aaf/GMIT-12-15.pdf",
    "sf_mpq2_validation.html": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3513374/",
    "who_gdm_2013.html": "https://www.who.int/publications/i/item/WHO-NMH-MND-13.2",
    "who_gdm_2013.pdf": "https://iris.who.int/bitstream/handle/10665/85975/WHO_NMH_MND_13.2_eng.pdf",
    "who_pph_2025.html": "https://www.who.int/news/item/05-10-2025-global-health-agencies-issue-new-recommendations-to-help-end-deaths-from-postpartum-haemorrhage",
    "who_anaemia_2024.pdf": "https://iris.who.int/bitstream/handle/10665/376196/9789240088542-eng.pdf",
    "who_mec_2025.html": "https://www.who.int/publications/i/item/9789240115583",
    "rcog_icp_2022.html": "https://www.rcog.org.uk/guidance/browse-all-guidance/green-top-guidelines/intrahepatic-cholestasis-of-pregnancy-green-top-guideline-no-43/",
    "musa_2022.html": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9328356/",
    "iciq_ui_sf.html": "https://iciq.net/iciq-ui-sf",
    "pedt_2007.html": "https://pubmed.ncbi.nlm.nih.gov/17275165/",
    "shim_1999.html": "https://pubmed.ncbi.nlm.nih.gov/10637462/",
    "quicki_2000.html": "https://pubmed.ncbi.nlm.nih.gov/10902785/",
    "ams_original.html": "https://pmc.ncbi.nlm.nih.gov/articles/PMC155679/",
    "ics_popq.pdf": "https://www.ics.org/Wasabi/Documents/DocumentsDownload.aspx?DocumentID=5120",
    "rcog_pms.html": "https://www.rcog.org.uk/for-the-public/browse-our-patient-information/managing-premenstrual-syndrome-pms/",
    "rcog_37a_2015_amended_2023.pdf": "https://www.rcog.org.uk/media/m4mbpjwi/gtg-no37a-2015_amended-2023.pdf",
    "rcog_37a_position_statement_2026.pdf": "https://www.rcog.org.uk/media/bzkdicre/position-statement-gtg37a-final-version.pdf",
    "isshp_2021.pdf": "https://isshp.org/wp-content/uploads/2023/09/ISSHP-2021-guidelines.pdf",
    "nice_ng133.html": "https://www.nice.org.uk/guidance/ng133/chapter/recommendations",
    "nice_ng25.html": "https://www.nice.org.uk/guidance/ng25/chapter/Recommendations",
    "nice_ng229.html": "https://www.nice.org.uk/guidance/ng229/chapter/recommendations",
    "nice_cg122.html": "https://www.nice.org.uk/guidance/cg122/chapter/recommendations",
    "cope_epds.html": "https://www.cope.org.au/health-professionals/screening-and-assessment-tools/using-the-epds-as-a-screening-tool",
    "fda_roma_elecsys.pdf": "https://www.accessdata.fda.gov/cdrh_docs/pdf15/K153607.pdf",
    "roag_catalog.html": "https://roag-portal.ru/recommendations_obstetrics",
    "ru_fgr.pdf": "https://drive.google.com/uc?export=download&id=1wY4larPpgCJINGcC3iT81Ovkj9VtnuV4",
    "ru_vte.pdf": "https://drive.google.com/uc?export=download&id=1dQOuOlhcx90O5Z7Y2sVPMlrT9EEkz7TK",
    "ru_gdm.pdf": "https://drive.google.com/uc?export=download&id=1VsGbb6LQ1kfiG4wHYwoAbK56z0L8Ik9s",
    "ru_preeclampsia.pdf": "https://drive.google.com/uc?export=download&id=1_XxcivLg5KpPTrNNBtExJYa83Yg29suj",
    "ru_preterm.pdf": "https://drive.google.com/uc?export=download&id=1vA-xh3SsaUMCPr0eafhD8iAtS1OK1KbL",
    "ru_cervical_insufficiency.pdf": "https://drive.google.com/uc?export=download&id=1kvUL0_ETu7eXtZJUN22xAUXy2XY9RvEW",
    "ru_postpartum_haemorrhage.pdf": "https://drive.google.com/uc?export=download&id=1IpVtg0n5Ym_HL3dYjGeyDn-t3u0zR6kw",
}
RUSSIAN_GUIDELINES = {
    'ru_urinary_incontinence.pdf': 'https://drive.google.com/uc?export=download&id=1XL1aIw_I3Jw80pzHpaU2ansODfUElry-',
    'ru_fibroids.pdf': 'https://drive.google.com/uc?export=download&id=1W57cS9Yq1DoJB8GNLmPny1hpI-pC5bXV',
    'ru_prolapse.pdf': 'https://drive.google.com/uc?export=download&id=1-8Jt5XpGOImtd3M3yShY8EbiAMHz4_Lk',
    'ru_pcos.pdf': 'https://drive.google.com/uc?export=download&id=13EufwAcG9bPhJq18-LVeyUVVCszUuIdv',
    'ru_adnexal_mass.pdf': 'https://drive.google.com/uc?export=download&id=1gPndCAAaF38_Ok3TgdKu7LdCPbBoPyL7',
    'ru_cervix.pdf': 'https://drive.google.com/uc?export=download&id=14IHQPkUfbnUDFvHa5o-gIgr-2qGQZfsY',
    'ru_icp.pdf': 'https://drive.google.com/uc?export=download&id=1JKKkMW9tjGUhyqD2_vudCWIAQwvXV7Sl',
    'ru_normal_pregnancy.pdf': 'https://drive.google.com/uc?export=download&id=1phzHAPdlAJszo0kyR-nkzCLM4bCXRoa-',
    'ru_postpartum_care.pdf': 'https://drive.google.com/uc?export=download&id=1p-cpmWJEEHf9CCUIMF-f2HaaJya-V3oz',
}


STRING = r'"(?:[^"\\]|\\.)*"|\x27(?:[^\x27\\]|\\.)*\x27'


def decode_string(token: str) -> str:
    """Декодировать только строковый литерал, не выражение или код."""
    return json.loads(token) if token.startswith('"') else ast.literal_eval(token)


def fetch_source(item: tuple[str, Path]) -> dict:
    """Сохранить один источник и его фактическую контрольную сумму."""
    url, path = item
    record = {"url": url, "path": str(path.relative_to(ROOT))}
    temporary = path.with_suffix(path.suffix + ".download")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # curl использует системное хранилище доверия. Проверка TLS не отключается.
        response = subprocess.run(
            ["curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https", "--proto-redir", "=https",
             "--max-time", "30", "--max-filesize", str(20 * 1024 * 1024),
             "--output", str(temporary), "--write-out", "%{url_effective}\n%{content_type}",
             quote(url, safe=":/?=&%")], capture_output=True, check=True, timeout=35,
        )
        body = temporary.read_bytes()
        if path.suffix == ".pdf" and not body.startswith(b"%PDF-"):
            raise ValueError("Вместо PDF получен HTML или другой формат")
        temporary.replace(path)
        metadata = response.stdout.decode().splitlines()
        record.update(status="downloaded", sha256=hashlib.sha256(body).hexdigest(),
                      bytes=len(body), content_type=metadata[-1] if metadata else None,
                      final_url=metadata[0] if metadata else url,
                      downloaded_at=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        record.update(status="failed", error=str(error))
    finally:
        temporary.unlink(missing_ok=True)
    return record


def extract_catalog() -> dict:
    """Извлечь маршруты, названия и ссылки из сохраненного bundle статически."""
    bundle = (DESTINATION / "fomin/app.js").read_text()
    home = bundle[bundle.index('tools:[{name:'):]
    home = home[:home.index(']}),methods:')]
    cards = []
    for match in re.finditer(r'\{name:("(?:[^"\\]|\\.)*"|\x27[^\x27]*\x27)(.*?type:"(?:calc|form|doctor|table)")', home):
        tail = match.group(2)
        url_match = re.search(r'url:"([^"]+)"', tail)
        type_match = re.search(r'type:"([^"]+)"', tail)
        if url_match and type_match:
            cards.append({"title": decode_string(match.group(1)),
                          "route": url_match.group(1), "kind": type_match.group(1)})
    modules = {}
    for match in re.finditer(r'options\.__file="(src/components/calcs/[^"]+)"', bundle):
        start = bundle.rfind('function(t,s,a)', 0, match.start())
        block = bundle[start:match.end()]
        strings = [decode_string(m.group(1)) for m in re.finditer(r'_v\((' + STRING + r')\)', block)]
        strings += [decode_string(m.group(1)) for m in re.finditer(r'text:(' + STRING + r')', block)]
        modules[match.group(1)] = {
            "text": [value.strip() for value in strings if value.strip()],
            "assets": sorted(set(re.findall(r'["\x27](/assets/[^"\x27]+)["\x27]', block))),
            "external_links": sorted(set(re.findall(r'href:"(https?://[^"]+)"', block))),
        }
    catalog = {"source": FOMIN_URL, "cards": cards, "components": modules,
               "note": "Статический разбор источника; загруженный JavaScript не исполнялся."}
    (DESTINATION / "fomin/catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    return catalog


def local_source_matches(record: dict | None) -> bool:
    """Проверить, что ранее скачанный источник действительно сохранился неизменным."""
    if not record or record.get("status") != "downloaded":
        return False
    path = ROOT / record["path"]
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--only-missing", action="store_true", help="Не скачивать заново успешные источники")
    args = parser.parse_args()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    manifest_path = DESTINATION / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    records = {record["url"]: record for record in previous}
    if args.download:
        initial = [(FOMIN_URL + "/", DESTINATION / "fomin/index.html"),
                   (FOMIN_URL + "/assets/js/app.js", DESTINATION / "fomin/app.js")]
        if args.only_missing:
            initial = [item for item in initial if not local_source_matches(records.get(item[0]))]
        for record in map(fetch_source, initial):
            records[record["url"]] = record
        bundle_path = DESTINATION / "fomin/app.js"
        if not bundle_path.exists():
            raise RuntimeError("Не удалось загрузить основной bundle")
        paths = set(re.findall(r'["\x27](/assets/[^"\x27]+)["\x27]', bundle_path.read_text()))
        paths.update(("/assets/css/app.css", "/assets/js/vendors.js"))
        if any(".." in PurePosixPath(path).parts or "?" in path or "#" in path for path in paths):
            raise ValueError("В исходнике найдены небезопасные или неоднозначные пути материалов")
        items = [(FOMIN_URL + path, DESTINATION / "fomin" / path.lstrip("/")) for path in sorted(paths)]
        items += [(url, DESTINATION / "guidelines" / name) for name, url in GUIDELINES.items()]
        items += [(url, DESTINATION / "russian_guidelines" / name) for name, url in RUSSIAN_GUIDELINES.items()]
        if args.only_missing:
            items = [item for item in items if not local_source_matches(records.get(item[0]))]
        with ThreadPoolExecutor(max_workers=6) as executor:
            for record in executor.map(fetch_source, items):
                records[record["url"]] = record
        manifest_path.write_text(json.dumps(list(records.values()), ensure_ascii=False, indent=2) + "\n")
    catalog = extract_catalog()
    print(f"Каталог: {len(catalog['cards'])} раздела; {len(catalog['components'])} компонентов")
    print(f"Источники: {sum(r['status'] == 'downloaded' for r in records.values())} загружено")
    for record in records.values():
        if record["status"] == "failed":
            print("Не загружено:", record["url"], record["error"])


if __name__ == "__main__":
    main()
