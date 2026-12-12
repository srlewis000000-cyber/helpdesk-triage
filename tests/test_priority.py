import pytest

from triage.priority import assign_priority


@pytest.mark.parametrize("text, category, expected", [
    # whole site + work stopped
    ("The entire office is down, nobody can get online", "network_vpn", "P1"),
    # whole site, no urgency words
    ("everyone on our floor has slow wifi", "network_vpn", "P2"),
    # a team that can't work
    ("our whole team can't work, outlook keeps crashing", "email", "P2"),
    # one user, normal ticket
    ("my vpn keeps disconnecting", "network_vpn", "P3"),
    # one user, urgent words still only P3
    ("my laptop won't turn on, urgent", "hardware", "P3"),
    # requests are low
    ("can you install visio when you get a chance", "software_install", "P4"),
    ("not urgent, need a second monitor", "hardware", "P4"),
])
def test_impact_urgency_matrix(text, category, expected):
    assert assign_priority(text, category).priority == expected


def test_security_is_never_below_p2():
    assert assign_priority("got a weird email, no rush", "security_incident").priority == "P2"


def test_ransomware_is_p1():
    result = assign_priority("files are encrypted and there's a ransom note", "security_incident")
    assert result.priority == "P1"
    assert any("ransom" in r for r in result.reasons)


def test_security_incident_across_site_is_p1():
    text = "everyone in the building got the same phishing email"
    assert assign_priority(text, "security_incident").priority == "P1"


def test_not_urgent_is_not_read_as_urgent():
    result = assign_priority("printer is low on toner, not urgent", "printer")
    assert result.urgency == "low"


def test_reasons_are_always_given():
    assert assign_priority("keyboard is sticky", "hardware").reasons
