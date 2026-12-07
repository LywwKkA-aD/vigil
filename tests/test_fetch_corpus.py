"""The converters of tools/fetch_corpus.py, on small inputs; nothing here touches the network."""
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("fetch_corpus", Path(__file__).parent.parent / "tools" / "fetch_corpus.py")
fc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fc)


def ref(external_id, url="https://attack.mitre.org/x"):
    return [{"source_name": "mitre-attack", "external_id": external_id, "url": url}]


STIX = {"type": "bundle", "id": "bundle--1", "objects": [
    {"type": "attack-pattern", "id": "attack-pattern--parent", "name": "OS Credential Dumping", "description": "Dump creds.",
     "external_references": ref("T1003"), "kill_chain_phases": [{"phase_name": "credential-access"}], "x_mitre_platforms": ["Windows"]},
    {"type": "attack-pattern", "id": "attack-pattern--sub", "name": "LSASS Memory", "x_mitre_is_subtechnique": True,
     "description": "Read LSASS memory.(Citation: Some Report)", "x_mitre_detection": "Monitor process access to lsass.exe.",
     "external_references": ref("T1003.001"), "kill_chain_phases": [{"phase_name": "credential-access"}], "x_mitre_platforms": ["Windows"]},
    {"type": "attack-pattern", "id": "attack-pattern--old", "name": "Old", "revoked": True, "external_references": ref("T9999")},
    {"type": "course-of-action", "id": "coa--1", "name": "Credential Access Protection", "description": "Use Credential Guard.",
     "external_references": ref("M1043")},
    {"type": "intrusion-set", "id": "is--1", "name": "APT-Example"},
    {"type": "x-mitre-detection-strategy", "id": "x-mitre-detection-strategy--1", "name": "Detect LSASS access",
     "external_references": ref("DET0001"), "x_mitre_analytic_refs": ["x-mitre-analytic--1"]},
    {"type": "x-mitre-analytic", "id": "x-mitre-analytic--1", "name": "Analytic 0001", "external_references": ref("AN0001"),
     "description": "Watch handles opened to lsass.exe.", "x_mitre_platforms": ["Windows"],
     "x_mitre_log_source_references": [{"name": "WinEventLog:Sysmon", "channel": "EventCode=10"}]},
    {"type": "relationship", "id": "relationship--3", "relationship_type": "detects", "source_ref": "x-mitre-detection-strategy--1",
     "target_ref": "attack-pattern--sub"},
    {"type": "relationship", "id": "relationship--1", "relationship_type": "mitigates", "source_ref": "coa--1", "target_ref": "attack-pattern--sub",
     "description": "Enable Credential Guard on Windows 10."},
    {"type": "relationship", "id": "relationship--2", "relationship_type": "uses", "source_ref": "is--1", "target_ref": "attack-pattern--sub",
     "description": "APT-Example used procdump on lsass.(Citation: X)"},
]}


def test_stix_objects_are_read_one_by_one_from_a_stream():
    raw = json.dumps(STIX, indent=1).encode()
    objects = list(fc.stream_stix_objects(io.BytesIO(raw), chunk_size=64))
    assert [o["id"] for o in objects] == [o["id"] for o in STIX["objects"]]


def test_attack_becomes_one_markdown_document_per_technique(tmp_path):
    raw = json.dumps(STIX).encode()
    count = fc.convert_attack(io.BytesIO(raw), tmp_path)
    assert count == {"techniques": 2, "mitigations": 1}
    text = (tmp_path / "techniques" / "T1003.001.md").read_text()
    assert text.startswith("# T1003.001 OS Credential Dumping: LSASS Memory\n")
    assert "Sub-technique of T1003 OS Credential Dumping" in text and "Citation" not in text
    assert "## Detection\n\nMonitor process access to lsass.exe." in text
    assert "### DET0001 Detect LSASS access" in text
    assert "- AN0001 (Windows): Watch handles opened to lsass.exe. Log sources: WinEventLog:Sysmon (EventCode=10)." in text
    assert "- M1043 Credential Access Protection: Enable Credential Guard on Windows 10." in text
    assert "APT-Example: APT-Example used procdump on lsass." in text
    assert not (tmp_path / "techniques" / "T9999.md").exists()
    assert "T1003.001 OS Credential Dumping: LSASS Memory" in (tmp_path / "mitigations" / "M1043.md").read_text()


CWE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7" xmlns:xhtml="http://www.w3.org/1999/xhtml" Name="CWE" Version="4.x">
<Weaknesses>
<Weakness ID="79" Name="Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')" Abstraction="Base" Status="Stable">
<Description>The product does not neutralize user input.</Description>
<Extended_Description><xhtml:p>Three kinds exist.</xhtml:p></Extended_Description>
<Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="74" View_ID="1000"/></Related_Weaknesses>
<Common_Consequences><Consequence><Scope>Confidentiality</Scope><Impact>Read Application Data</Impact></Consequence></Common_Consequences>
<Potential_Mitigations><Mitigation><Phase>Implementation</Phase><Description>Encode output.</Description></Mitigation></Potential_Mitigations>
<Observed_Examples><Observed_Example><Reference>CVE-2021-25926</Reference><Description>XSS in a search field.</Description></Observed_Example></Observed_Examples>
</Weakness>
<Weakness ID="1" Name="Gone" Abstraction="Base" Status="Deprecated"><Description>old</Description></Weakness>
</Weaknesses>
</Weakness_Catalog>"""


def test_cwe_becomes_one_markdown_document_per_weakness(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("cwec_v4.x.xml", CWE_XML)
    archive.seek(0)
    assert fc.convert_cwe(archive, tmp_path) == 1
    text = (tmp_path / "CWE-79.md").read_text()
    assert text.startswith("# CWE-79: Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting')\n")
    assert "Three kinds exist." in text and "ChildOf CWE-74" in text and "- Implementation: Encode output." in text
    assert "- CVE-2021-25926: XSS in a search field." in text and not (tmp_path / "CWE-1.md").exists()


MAN = """BWRAP(1)                       User Commands                       BWRAP(1)

NAME
       bwrap - container setup utility

OPTIONS
   General options
       --unshare-all
           Unshare all possible namespaces.

project 0.11                        2024-01-01                        BWRAP(1)
"""


def test_a_rendered_man_page_becomes_markdown_with_its_sections():
    md = fc.man_to_markdown(MAN, "bwrap", "1")
    assert md.startswith("# bwrap(1): container setup utility\n")
    assert "\n## OPTIONS\n" in md and "\n### General options\n" in md and "\n#### --unshare-all\n" in md
    assert "User Commands" not in md and "2024-01-01" not in md


def test_aws_llms_txt_gives_the_page_links():
    text = ("# Guide\n\n## [Security](https://docs.aws.amazon.com/g/latest/ug/security.md)\n"
            "- [A](https://docs.aws.amazon.com/g/latest/ug/a.md): about A\n- [Other](https://example.org/x.md)\n"
            "- [A again](https://docs.aws.amazon.com/g/latest/ug/a.md)\n")
    assert fc.llms_links(text, "https://docs.aws.amazon.com/g/latest/ug/") == [
        ("Security", "https://docs.aws.amazon.com/g/latest/ug/security.md"), ("A", "https://docs.aws.amazon.com/g/latest/ug/a.md")]


def test_learn_toc_gives_the_pages_of_the_docset_only():
    toc = {"items": [{"href": "./", "toc_title": "Home"},
                     {"toc_title": "Concepts", "children": [{"href": "overview", "toc_title": "Overview"},
                                                            {"href": "../keys/about-keys", "toc_title": "Keys"},
                                                            {"href": "/en-us/azure/other/page", "toc_title": "Elsewhere"},
                                                            {"href": "https://example.org/", "toc_title": "Outside"},
                                                            {"href": "overview#part", "toc_title": "Again"}]}]}
    base = "https://learn.microsoft.com/en-us/azure/key-vault/general/"
    assert fc.toc_links(toc, base, allow=["https://learn.microsoft.com/en-us/azure/key-vault/"]) == [
        ("Overview", "https://learn.microsoft.com/en-us/azure/key-vault/general/overview"),
        ("Keys", "https://learn.microsoft.com/en-us/azure/key-vault/keys/about-keys")]


def test_learn_page_titles_lose_the_site_name():
    page = "---\ntitle: Azure Key Vault Overview - Azure Key Vault | Microsoft Learn\nupdated_at: x\n---\n\n# Azure Key Vault Overview\n"
    assert fc.clean_learn_markdown(page).startswith("---\ntitle: Azure Key Vault Overview - Azure Key Vault\n")


@pytest.mark.parametrize("url, path", [
    ("https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles.md", "id_roles.md"),
    ("https://learn.microsoft.com/en-us/azure/key-vault/general/overview", "general/overview.md"),
])
def test_file_names_are_safe(url, path):
    base = url.rsplit("/", 2)[0] + "/" if "learn" in url else url.rsplit("/", 1)[0] + "/"
    assert fc.local_name(url, base) == path


def test_each_option_of_a_man_page_becomes_its_own_section():
    page = ("SSHD_CONFIG(5)            File Formats Manual            SSHD_CONFIG(5)\n\nNAME\n       sshd_config \u2014 OpenSSH daemon "
            "configuration file\n\nDESCRIPTION\n       The file contains keyword-argument pairs, one per line.\n       More text "
            "of the paragraph.\n\n       PermitRootLogin\n              Specifies whether root can log in using ssh(1).\n\n"
            "       PermitTTY\n              Specifies whether pty(4) allocation is permitted.\n")
    md = fc.man_to_markdown(page, "sshd_config", "5")
    assert md.startswith("# sshd_config(5): OpenSSH daemon configuration file\n")
    assert "\n### PermitRootLogin\n" in md and "\n### PermitTTY\n" in md
    assert "### The file contains" not in md and "### More text" not in md
    assert "Specifies whether root can log in" in md


def test_an_option_right_under_a_section_heading_is_a_section_too():
    page = ("SYSTEMD.EXEC(5)        systemd.exec        SYSTEMD.EXEC(5)\n\nSECURITY\n       NoNewPrivileges=\n"
            "           Takes a boolean argument.\n")
    assert "\n### NoNewPrivileges=\n" in fc.man_to_markdown(page, "systemd.exec", "5")


def test_the_whole_guide_in_one_page_is_not_fetched():
    text = ("- [All](https://docs.aws.amazon.com/g/latest/ug/full.md)\n"
            "- [A](https://docs.aws.amazon.com/g/latest/ug/a.md)\n")
    assert fc.llms_links(text, "https://docs.aws.amazon.com/g/latest/ug/") == [("A", "https://docs.aws.amazon.com/g/latest/ug/a.md")]
