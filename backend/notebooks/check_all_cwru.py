
import os
import scipy.io as sio

expected = {
    "normal": [97, 98, 99, 100],
    "inner_race": [105, 106, 107, 108, 169, 170, 171, 172],
    "ball": [118, 119, 120, 121, 185, 186, 187, 188],
    "outer_race": [130, 131, 132, 133, 197, 198, 199, 200]
}

ok = 0
bad = []

for category, numbers in expected.items():
    for n in numbers:
        path = os.path.join("data", "cwru", category, f"{n}.mat")

        if not os.path.exists(path):
            bad.append((f"{category}/{n}.mat", "Missing"))
            continue

        try:
            data = sio.loadmat(path)
            keys = [k for k in data if "DE_time" in k]

            if not keys:
                bad.append((f"{category}/{n}.mat", "No DE_time key"))
            else:
                ok += 1
                print(f"OK: {category}/{n}.mat")

        except Exception as e:
            bad.append((f"{category}/{n}.mat", str(e)))

print("\n-------------------------")
print(f"SUCCESSFULLY CHECKED: {ok}/28")
print("PROBLEMS:", bad if bad else "None")
