import platform
def mock_wmi_query(*args, **kwargs):
    return ("10.0.19045", "1", "10", 0, 0)
platform._wmi_query = mock_wmi_query
print("WMI HANG WORKAROUND APPLIED!", flush=True)
