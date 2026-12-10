
import pandas as pd
from pathlib import Path
from io import BytesIO


def load_csv(file):
    """
    Load a CSV file into a pandas DataFrame.
    Supports local file paths and Streamlit uploads.
    """

    # Check whether a file was provided
    if file is None:
        raise ValueError("No file was provided.")

    # Get the file name
    if isinstance(file, (str, Path)):
        filename = str(file)
    else:
        filename = getattr(file, "name", "")

    # Allow only CSV files
    if filename and not filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files are supported.")

    # Read the file into memory
    try:
        if isinstance(file, (str, Path)):
            raw_data = Path(file).read_bytes()
        else:
            file.seek(0)
            raw_data = file.read()

    except (OSError, AttributeError, TypeError, ValueError) as e:
        raise ValueError(f"Unable to read the file: {e}") from e

    # Check for completely empty files
    if not raw_data or not raw_data.strip():
        raise ValueError("The CSV file is empty.")

    # Convert text streams into bytes if necessary
    if isinstance(raw_data, str):
        raw_data = raw_data.encode("utf-8")

    # Try common CSV encodings
    encodings = ["utf-8-sig", "cp1252", "latin-1"]

    # Detect UTF-16 byte order mark
    if raw_data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]

    for encoding in encodings:
        try:
            # Create a fresh buffer for every attempt
            df = pd.read_csv(
                BytesIO(raw_data),
                encoding=encoding,
                on_bad_lines="error"
            )
            # Convert empty and whitespace-only strings to missing values
            df = df.replace(r"^\s*$", pd.NA, regex=True)

            # Check for CSV files with headers but no rows
            if df.empty:
                raise ValueError("The CSV contains no data rows.")

            return df

        except UnicodeDecodeError:
            continue

        except pd.errors.EmptyDataError as e:
            raise ValueError(
                "The CSV contains no readable data."
            ) from e

        except pd.errors.ParserError as e:
            raise ValueError(
                "Invalid CSV format. Check the file structure."
            ) from e

    raise ValueError("Unable to decode the CSV file.")


def profile_data(df):
    """
    Generate a basic profile of the dataset.
    Returns a dictionary containing dataset statistics.
    """

    rows, columns = df.shape

    profile = {
        # Dataset dimensions
        "rows": rows,
        "columns": columns,

        # Data type of each column
        "dtypes": df.dtypes.astype(str).to_dict(),

        # Total memory usage in bytes
        "memory_usage": int(
            df.memory_usage(deep=True).sum()
        ),

        # Missing value percentage per column
        "missing_percentage": (
            df.isnull().mean() * 100
        ).fillna(0).round(2).to_dict(),

        # Number of unique non-null values per column
        "unique_counts": df.nunique().to_dict()
    }

    return profile

