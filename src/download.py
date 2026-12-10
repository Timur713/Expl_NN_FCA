"""Download official archives to data/, retaining only verified completed files."""
import os
from pathlib import Path
import urllib.request
from zipfile import ZipFile
from .data import digest, URL

SHA256 = {
    "AwA2-base.zip":"3f02f8a446e81eff4f9f7d2ebb3e10b73f7c4bba3b5fd7b3442a37d38f013bcc",
    "AwA2-features.zip":"38558b884166e4cff6180000b288bd95c6250f101d3673c0b73526d293b046fa",
}

def main():
    loc=Path("data")
    loc.mkdir(exist_ok=True)
    for name, hexdigest in SHA256.items():
        p=loc/name
        if p.exists() and digest(p)==hexdigest:
            print("verified",p)
            continue
        temp=p.with_suffix(".part")
        urllib.request.urlretrieve(URL+name,temp)
        if digest(temp)!=hexdigest:
            raise ValueError(f"SHA256 mismatch for {temp}; see official data version")
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"CRC mismatch for {temp}")
        os.replace(temp,p)
        print("downloaded",p)

if __name__=="__main__":
    main()
