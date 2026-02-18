"""
article_titles_en.py
────────────────────
English translations of Greek law article titles.
Used by the QA chain to present citations in English.

These are manually curated translations of the official article titles
from the Income Tax Code (KFE, N. 4172/2013).
"""

# KFE (N. 4172/2013) — Income Tax Code article titles
KFE_TITLES: dict[str, str] = {
    "1": "Scope of Application",
    "2": "Definitions",
    "3": "Tax Subjects",
    "4": "Tax Residency",
    "5": "Income Arising in Greece",
    "6": "Tax Year",
    "7": "Types of Income",
    "8": "Taxable Time",
    "9": "Withholding Tax Rates",
    "10": "Tax Scale for Employment and Pension Income",
    "11": "Employment Income",
    "12": "Benefits in Kind",
    "13": "Deductions from Income",
    "14": "Deductions for Employment Income and Pensions",
    "15": "Tax Rates",
    "16": "Tax Reduction Amounts",
    "17": "Tax on Agricultural Income [repealed]",
    "18": "Tax on Real Estate Income",
    "19": "Tax on Rent Income",
    "20": "Income from Transfer of Real Estate or Establishment of Rights in Rem",
    "21": "Business Activity Income",
    "22": "Deductible Business Expenses",
    "23": "Non-Deductible Business Expenses",
    "24": "Depreciation Deductions",
    "25": "Provisions and Doubtful Receivables",
    "26": "Valuation of Inventories",
    "27A": "Special Regime",
    "28": "Estimated Business Income",
    "29": "Tax Rates (Business)",
    "30": "Alternative Minimum Tax for Self-Employed",
    "31A": "Incentives for Mergers and Acquisitions",
    "32": "Determination of Taxable Income of Legal Entities",
    "33": "Non-Cooperative Jurisdictions and Entities",
    "34": "Income from Capital Gains and Disposal of Assets",
    "35": "Interest and Royalties",
    "36": "Dividends",
    "37": "Interest",
    "38": "Royalties",
    "39": "Capital Gains from Securities",
    "40": "Tax Rates for Capital and Investment Income",
    "41A": "Alternative Tax on Investments",
    "42": "Tax on Capital Transfer",
    "43": "Tax Rates (Capital Gains)",
    "44A": "Taxation and Withholding on Business Activity and Securities Income",
    "45": "Withholding on Interest",
    "46": "Withholding on Dividends",
    "47": "Income from Business Activity (Withholding)",
    "48": "Adjustment of Deductible Expenses",
    "49": "Thin Capitalization",
    "50": "Transfer Pricing",
    "51A": "Anti-Avoidance Rules",
    "52": "Provisional Tax for Legal Entities",
    "53": "Provisional Tax (Individual)",
    "54": "Offsetting and Refund",
    "55": "Mergers and Transfers of SE or SCE Entities",
    "56": "Cross-Border Conversions",
    "57A": "Provisions",
    "58": "Tax Rates (Legal Entities)",
    "59": "Tax on Vessel Profits",
    "60": "Tax Rates (Vessels)",
    "61A": "Rules on Reporting",
    "62": "Obligations for Reporting",
    "63": "Obligation for Electronic Transaction Reporting",
    "64": "Tax Certificate Obligations",
    "65": "Rules on Withholding Tax and Advance Tax from Foreign Sources",
    "66": "Alternative Minimum Income Tax (AMIT)",
    "67": "Determination and Collection of Withholding Tax on Income in Greece",
    "68": "Determination and Collection of Withholding Tax on Foreign Income in Greece",
    "69": "Tax Rates for International Holding Companies and Special Purpose Vehicles",
    "70": "Double Taxation Treaty Provisions and International Tax Obligations for Special Entities",
    "71": "Tax Rates for Withholding Tax on Income from Securities",
    "72": "Tax Rates for Income from Capital",
}


def _normalize_article_number(num: str) -> str:
    """Normalize Greek letter suffixes to Latin (e.g., '31α' → '31A')."""
    greek_to_latin = str.maketrans("αβγδεΑΒΓΔΕ", "ABCDEABCDE")
    return num.translate(greek_to_latin).upper()


def translate_article_title(article_number: str, title_el: str | None) -> str | None:
    """
    Translate a Greek article title to English.
    Falls back to the original Greek title if no translation is available.
    """
    if title_el is None:
        return None
    # Try exact match first, then normalized
    if article_number in KFE_TITLES:
        return KFE_TITLES[article_number]
    normalized = _normalize_article_number(article_number)
    return KFE_TITLES.get(normalized, title_el)
