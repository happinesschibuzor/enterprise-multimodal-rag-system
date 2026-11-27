from importlib.metadata import distributions, version
from packaging.requirements import Requirement

packages = [
    "pydantic",
    "langchain-core",
    "langchain-litellm",
    "litellm",
    "openevals",
    "langsmith",
]

print("PACKAGE VERSIONS")

for package in packages:
    try:
        print(f"{package}: {version(package)}")
    except Exception as e:
        print(f"{package}: Not found ({e})")


print("\nPACKAGES THAT DEPEND ON LANGCHAIN-CORE")

for dist in distributions():
    for raw_requirement in dist.requires or []:
        try:
            requirement = Requirement(raw_requirement)

            if requirement.name.lower().replace("_", "-") == "langchain-core":
                print(
                    f"{dist.metadata['Name']} "
                    f"-> {raw_requirement}"
                )

        except Exception:
            continue