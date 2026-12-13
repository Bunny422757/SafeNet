"""Use the operating system certificate store for outbound HTTPS."""

import truststore


def configure_tls_trust():
    """Make Python HTTPS clients use the Windows trusted root store.

    This preserves normal certificate and hostname validation, including
    organisation-specific trusted roots that are not present in certifi.
    """
    truststore.inject_into_ssl()
