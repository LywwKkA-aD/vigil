from vigil.index.idents import extract


def test_security_identifiers_are_found_whole_and_in_lower_case():
    text = ("OS Credential Dumping: LSASS Memory (T1003.001) under TA0006, mitigated by M1040. See CVE-2026-1234, "
            "CWE-79 and CAPEC-63.")
    assert {"t1003.001", "ta0006", "m1040", "cve-2026-1234", "cwe-79", "capec-63"} <= extract(text)
    assert "t1003" not in extract(text)


def test_flags_keys_and_names_of_code():
    text = ("Use --unshare-all and --die-with-parent. Set securityContext.runAsNonRoot and allowPrivilegeEscalation; "
            "never mount hostPath. Drop CAP_SYS_ADMIN, check kernel.yama.ptrace_scope and ip_forward. "
            "The policy needs iam:PassRole and s3:GetObject; AssumeRole returns keys. Read /etc/shadow.")
    found = extract(text)
    assert {"--unshare-all", "--die-with-parent", "securitycontext.runasnonroot", "runasnonroot", "allowprivilegeescalation",
            "hostpath", "cap_sys_admin", "kernel.yama.ptrace_scope", "ip_forward", "iam:passrole", "s3:getobject",
            "assumerole", "/etc/shadow"} <= found


def test_ordinary_words_numbers_and_urls_are_not_identifiers():
    found = extract("The quick brown fox, version 1.2.3, e.g. this. Visit https://example.org/a/b for more - or -- not.")
    assert found == set() or found <= {"example.org"}


def test_cloud_control_and_finding_identifiers():
    text = ("SEC01-BP01 says to separate workloads; MCSB DP-3 and IM-1; Security Hub control IAM.6 and EC2.19; "
            "finding UnauthorizedAccess:IAMUser/InstanceCredentialExfiltration.OutsideAWS.")
    assert {"sec01-bp01", "dp-3", "im-1", "iam.6", "ec2.19",
            "unauthorizedaccess:iamuser/instancecredentialexfiltration.outsideaws"} <= extract(text)
