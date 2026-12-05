from xllm.metrics import _tagged_metric_key


def test_metric_tag_is_not_duplicated():
    assert _tagged_metric_key("train/tv_loss", "train") == "train/tv_loss"


def test_metric_tag_is_added_to_unscoped_key():
    assert _tagged_metric_key("accept_proxy_pos_0", "train") == (
        "train/accept_proxy_pos_0"
    )


def test_metric_key_is_unchanged_without_tag():
    assert _tagged_metric_key("train/tv_loss", None) == "train/tv_loss"
