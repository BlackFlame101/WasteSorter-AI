"""Offline integration check using synthetic pixels only."""
import json
from io import BytesIO
from PIL import Image
from app.studio import predict, reports, models, devices, selected_key

if __name__ == "__main__":
    data = reports()
    json.dumps(data, allow_nan=False)
    print({k:len(v or []) for k,v in data["tables"].items()},flush=True)
    image = BytesIO()
    Image.new("RGB", (320,240), "green").save(image,"PNG")
    for device in devices:
        for key in models if device == "cpu" else [selected_key()]:
            deployed = key == selected_key()
            result = predict(key,device,image.getvalue(),deployed,None)
            json.dumps(result,allow_nan=False)
            assert len(result["raw_probabilities"]) == 5
            assert (result["accepted"] is not None) == deployed
            if deployed:
                assert result["cam"]["overlay"].startswith("data:image/png")
            print(device,key,"OK",flush=True)

