import urllib.request, uuid, io
from PIL import Image

output = io.BytesIO()
Image.new("RGB", (1, 1)).save(output, format="PNG")
img_bytes = output.getvalue()

boundary = uuid.uuid4().hex
body = (
    b"--" + boundary.encode() + b"\r\n"
    b"Content-Disposition: form-data; name=\"image\"; filename=\"test.png\"\r\n"
    b"Content-Type: image/png\r\n\r\n" +
    img_bytes + b"\r\n"
    b"--" + boundary.encode() + b"--\r\n"
)

req = urllib.request.Request("http://127.0.0.1:5000/predict/image", data=body, method="POST")
req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

try:
    resp = urllib.request.urlopen(req)
    print(resp.read().decode())
except Exception as e:
    print("Failed:", e, e.read().decode() if hasattr(e, "read") else "")
