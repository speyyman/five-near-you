"""Write a small made-up archive: brighter photos score higher; 5 photos are duplicated; 2 listings have no photo."""
import io, sys, uuid, zipfile
import numpy as np, pandas as pd
from PIL import Image

r = np.random.default_rng(0)


def jpg(brightness):
    a = np.clip(r.normal(brightness, 40, (12, 12, 3)), 0, 255).astype("uint8")
    f = io.BytesIO()
    Image.fromarray(a).resize((200, 160)).save(f, "JPEG")
    return f.getvalue()


with zipfile.ZipFile(sys.argv[1], "w") as z:
    rows = []
    for i in range(200):
        b = r.uniform(40, 210)
        data, score = jpg(b), int(np.clip(b / 2.1 + r.normal(0, 5), 1, 100))
        for _ in range(2 if i < 5 else 1):
            pid = uuid.UUID(bytes=r.bytes(16)).hex
            z.writestr(f"paw/train/{pid}.jpg", data)
            rows.append([pid, i % 2, score])
    z.writestr("paw/train.csv", pd.DataFrame(rows, columns=["Id", "Eyes", "Pawpularity"]).to_csv(index=False))
    z.writestr("adopt/train/train.csv", pd.DataFrame(
        {"PetID": [f"p{i}" for i in range(20)], "State": 41326, "AdoptionSpeed": 1}).to_csv(index=False))
    z.writestr("adopt/StateLabels.csv", "StateID,StateName\n41326,Selangor\n")
    for i in range(18):
        for n in (1, 2):
            z.writestr(f"adopt/train_images/p{i}-{n}.jpg", jpg(120))
