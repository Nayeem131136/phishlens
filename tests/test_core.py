import pytest

from phishlens import features
from phishlens.security import normalize_url


@pytest.fixture(scope="module")
def client():
    from app import create_app
    return create_app().test_client()


def test_feature_vector_is_complete():
    f = features.lexical("https://login-secure.paypal.example.xyz/a")
    assert list(f) == features.FEATURES
    assert f["hyph_host"] == 1 and f["kw_host"] >= 2 and f["https"] == 1


def test_ip_domain_detected():
    assert features.lexical("http://185.23.4.9/login")["is_ip"] == 1


def test_path_is_ignored():
    assert features.lexical("https://github.com/a/b?x=1") == features.lexical("https://github.com")


@pytest.mark.parametrize("bad", ["", "ftp://x.com", "javascript:alert(1)", "http://" + "a" * 3000, "http://localhost"])
def test_normalize_rejects_bad_urls(bad):
    with pytest.raises(ValueError):
        normalize_url(bad)


def test_known_domain_rules():
    assert features.is_known("https://www.google.com/search") == "google.com"
    assert features.is_known("https://google.com.account-check.xyz") is None
    assert features.is_known("https://sites.google.com/view/x") is None      # shared hosting is never trusted


def analyse(client, url):
    return client.post("/api/analyze", json={"url": url}).json


@pytest.mark.parametrize("url", ["http://paypal-secure-login.verify-account.xyz/signin", "http://185.23.4.9/bank/login.php",
                                 "https://netflix-billing-update.xyz", "https://sites.google.com/view/amazon-verify"])
def test_phishing_style_urls_flagged(client, url):
    assert analyse(client, url)["ensemble"]["verdict"] == "PHISHING"


@pytest.mark.parametrize("url", ["https://github.com", "https://www.wikipedia.org", "https://stackoverflow.com/questions/1",
                                 "https://accounts.google.com/signin"])
def test_legit_urls_pass(client, url):
    assert analyse(client, url)["ensemble"]["verdict"] == "LEGITIMATE"


def test_api_shape_and_validation(client):
    r = analyse(client, "https://example.org")
    assert len(r["models"]) == 6 and len(r["shap"]) == 8 and r["notes"]
    assert client.post("/api/analyze", json={"url": ""}).status_code == 400
    assert len(client.get("/api/examples").json) == 6
    assert client.get("/api/insights").json["metrics"]["_meta"]["features"] == 20
