import runpy
import sys
import pandas as pd

from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DASHBOARD_PATH = PROJECT_ROOT / "dashboard" / "app.py"
RUN_DIR = PROJECT_ROOT / "reports" / "runs" / "priority1_causal_v1"

VIEWS = [
    "Live Prediction",
    "Historical Trends",
    "Congestion Heatmap",
    "Road Comparison",
    "Model Performance",
    "Feature Importance",
    "Forecast Visualisation",
    "Prediction Confidence",
    "Weather vs Traffic",
]

EXPECTED_HEADERS = {
    "Live Prediction": "Next 30-Minute Traffic Prediction",
    "Historical Trends": "Historical Traffic Trends",
    "Congestion Heatmap": "Traffic Congestion Heatmap",
    "Road Comparison": "Road-wise Traffic Comparison",
    "Model Performance": "Model Performance",
    "Feature Importance": "Feature Importance",
    "Forecast Visualisation": "Traffic Forecast Visualisation",
    "Prediction Confidence": "Prediction Confidence",
    "Weather vs Traffic": "Weather vs Traffic Analysis",
}

_CACHE = {}

class _Column:
    def __enter__(self):
        return self
    
    def __exit__(self, *_):
        return False

class _Sidebar:
    def __init__(self, selected_view):
        self.selected_view = selected_view
    
    def selectbox(self, label, options):
        if label == "Select Dashboard View":
            return self.selected_view
        return options[0]
    
    def __getattr__(self, _):
        return lambda *args, **kwargs: None

class _StreamlitStub:
    def __init__(self, selected_view):
        self.sidebar = _Sidebar(selected_view)
        self.headers = []
        self.subheaders = []
        self.dataframes = []
        self.charts = []
        self.infos = []
        self.warnings = []
        self.errors = []
    
    def cache_data(self, function):
        return self._cache(function)
    
    def cache_resource(self, function):
        return self._cache(function)
    
    @staticmethod
    def _cache(function):
        def cached(*args, **kwargs):
            if function.__name__ not in _CACHE:
                _CACHE[function.__name__] = function(*args, **kwargs)
            return _CACHE[function.__name__]
        
        return cached
    
    def set_page_config(self, *args, **kwargs):
        pass
    
    def title(self, *_args, **_kwargs):
        pass
    
    def caption(self, *_args, **_kwargs):
        pass
    
    def header(self, value, **_kwargs):
        self.headers.append(value)
    
    def subheader(self, value, **_kwargs):
        self.subheaders.append(value)
    
    def columns(self, count):
        return [_Column() for _ in range(count)]
    
    def dataframe(self, value, **_kwargs):
        self.dataframes.append(value.copy())
    
    def plotly_chart(self, value, **_kwargs):
        self.charts.append(value)
    
    def info(self, value, **_kwargs):
        self.infos.append(str(value))
    
    def warning(self, value, **_kwargs):
        self.warnings.append(str(value))
    
    def error(self, value, **_kwargs):
        self.errors.append(str(value))
    
    def metric(self, *_args, **_kwargs):
        pass
    
    def write(self, *_args, **_kwargs):
        pass
    
    def stop(self):
        raise RuntimeError("Dashboard stopped after a load error")

def _run_view(monkeypatch, view):
    streamlit_stub = _StreamlitStub(view)
    
    monkeypatch.setitem(sys.modules, "streamlit", streamlit_stub)
    
    runpy.run_path(str(DASHBOARD_PATH), run_name=f"dashboard_{view}")
    
    return streamlit_stub

def test_all_nine_views_render_against_priority1_outputs(monkeypatch):
    for view in VIEWS:
        rendered = _run_view(monkeypatch, view)
        
        assert EXPECTED_HEADERS[view] in rendered.headers
        assert not rendered.errors
        
        assert not any(
            "Prediction could not be generated" in warning
            for warning in rendered.warnings
        )
    
    importance = _run_view(monkeypatch, "Feature Importance")
    
    assert len(importance.charts) == 1
    
    assert not any(
        "Feature importance is not available" in info
        for info in importance.infos
    )
    
    confidence = _run_view(monkeypatch, "Prediction Confidence")
    assert any("not calibrated probabilities" in info for info in confidence.infos)

def test_model_performance_uses_priority1_report(monkeypatch):
    expected_results = pd.read_csv(RUN_DIR / "evaluation_results.csv")
    
    rendered = _run_view(monkeypatch, "Model Performance")
    
    assert "LSTM vs Best Classical Model" in rendered.subheaders
    assert len(rendered.dataframes) >= 2
    
    comparison = rendered.dataframes[1]
    
    expected_comparison = expected_results.set_index("Task").loc[
        ["Traffic Volume", "LSTM Traffic Volume"], ["RMSE", "MAE", "MAPE"]
    ]
    
    pd.testing.assert_frame_equal(
        comparison[["RMSE", "MAE", "MAPE"]].reset_index(drop=True),
        expected_comparison.reset_index(drop=True),
        check_dtype=False,
    )
