"""Category and priority labels shared by the generator, model, CLI and web app."""

# category id -> (display name, queue that should get the ticket)
CATEGORIES = {
    "account_access": ("Password / account", "Identity & Access"),
    "network_vpn": ("Network / VPN", "Network Ops"),
    "hardware": ("Hardware", "Desktop Support"),
    "software_install": ("Software install", "Desktop Support"),
    "email": ("Email", "Messaging"),
    "printer": ("Printer", "Desktop Support"),
    "security_incident": ("Security incident", "Security Operations"),
}

PRIORITIES = {
    "P1": "Critical - many users down or active security incident",
    "P2": "High - a team is blocked or security risk",
    "P3": "Normal - one user, or a team with a workaround",
    "P4": "Low - request or question, no work stopped",
}


def display_name(category: str) -> str:
    return CATEGORIES[category][0]


def queue_for(category: str) -> str:
    return CATEGORIES[category][1]
