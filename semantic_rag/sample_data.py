"""Sample knowledge base + labelled query set for a fictional cloud-storage help center.

INTENTS is what makes the benchmark meaningful: each intent has several
paraphrases (should share one cached answer) and a complexity label (what the
router should choose). Several intents deliberately look alike
(reset password vs. change email, cancel vs. upgrade vs. refund, delete account
vs. recover file) to test the cache for false hits.
"""
from __future__ import annotations

DOCS = [
    "To reset your password, click 'Forgot password' on the login page and follow the emailed link. The link expires in 30 minutes.",
    "To change your account email, open Settings > Profile, enter the new address and confirm it with the verification code sent to that address.",
    "The Free plan includes 5 GB of storage. Pro includes 2 TB for $10 per month. Team includes 5 TB per user for $18 per month.",
    "Upgrade from Settings > Billing > Change plan. The change applies immediately and the price is prorated for the rest of the billing period.",
    "Cancel any time in Settings > Billing > Cancel subscription. Access continues until the end of the billing period. Partial months are not refunded.",
    "Annual plans can be refunded within 14 days of purchase. Monthly plans are not refundable.",
    "Right-click a file, choose Share, then enter an email address or create a link. Links can be view-only or editable and can have an expiry date.",
    "Enable two-factor authentication under Settings > Security. Use an authenticator app or SMS, and store your backup codes somewhere safe.",
    "When two devices edit the same file offline, the service keeps both versions and renames the later one 'conflicted copy'. Open version history to compare both versions and restore or merge the one you want.",
    "Files are encrypted with AES-256 at rest and TLS 1.3 in transit. Team plans can enable customer-managed keys so only your organization holds the decryption keys; default encryption keys are managed by the service.",
    "The maximum size of a single file is 50 GB on Pro and Team, and 2 GB on Free.",
    "Version history keeps 30 days of versions on Free, 1 year on Pro and unlimited history on Team. Restore a version from the file's context menu.",
    "Delete your account from Settings > Privacy > Delete account. All data is permanently removed after 30 days.",
    "Deleted files stay in Trash for 30 days and can be restored from there with one click.",
    "The API allows 100 requests per minute per token on Pro and 1,000 on Team. Exceeding the limit returns HTTP 429 with a Retry-After header.",
    "Mark files as 'Available offline' on mobile or desktop. Changes you make offline sync automatically when you reconnect.",
    "To move large amounts of data from another provider, use the bulk import tool or the API. Imports run in the background, preserve folder structure, and can be paused and resumed. Plan for rate limits and verify checksums afterwards.",
    "SMS codes are convenient but can be intercepted through SIM swapping. Authenticator apps generate codes on your device and are more secure; hardware keys offer the strongest protection.",
]

# (intent_id, complexity, [paraphrases])
INTENTS: list[tuple[str, str, list[str]]] = [
    ("pw_reset", "simple", [
        "How do I reset my password?",
        "I forgot my password, how can I reset it",
        "What are the steps to reset a forgotten password?",
        "reset my account password",
    ]),
    ("change_email", "simple", [
        "How do I change my email address?",
        "Where can I change the email on my account?",
        "How to update my account email",
        "Change email address on my account steps",
    ]),
    ("storage_free", "simple", [
        "How much storage do I get on the free plan?",
        "What is the storage limit for free accounts?",
        "free plan storage size",
        "How many GB does the free plan include?",
    ]),
    ("price_pro", "simple", [
        "How much does the Pro plan cost?",
        "What is the price of the Pro plan per month?",
        "Pro plan monthly price",
        "How much do I pay each month for Pro?",
    ]),
    ("upgrade", "simple", [
        "How do I upgrade my plan?",
        "Where do I change my subscription plan?",
        "Steps to upgrade to Pro",
        "upgrade my subscription plan",
    ]),
    ("cancel", "simple", [
        "How do I cancel my subscription?",
        "I want to cancel my plan, what should I do",
        "Steps to cancel a subscription",
        "cancel my subscription",
    ]),
    ("refund", "simple", [
        "What is your refund policy?",
        "Can I get a refund on my annual plan?",
        "Are monthly plans refundable?",
        "refund policy for subscriptions",
    ]),
    ("share", "simple", [
        "How do I share a file with someone?",
        "How can I share a file by link?",
        "Steps to share a file",
        "share a file with another person",
    ]),
    ("twofa", "simple", [
        "How do I enable two-factor authentication?",
        "Turn on 2FA for my account",
        "set up two factor authentication",
        "How to enable 2FA",
    ]),
    ("size_limit", "simple", [
        "What is the maximum file size I can upload?",
        "Is there a limit on upload file size?",
        "max file size upload limit",
        "How big can a single file be?",
    ]),
    ("version_hist", "simple", [
        "How long is version history kept?",
        "How many days of file versions are stored?",
        "version history retention period",
        "How long do you keep old versions of files?",
    ]),
    ("delete_account", "simple", [
        "How do I delete my account?",
        "I want to permanently delete my account",
        "steps to delete account",
        "delete my account and data",
    ]),
    ("recover", "simple", [
        "How do I recover a deleted file?",
        "I deleted a file by accident, can I get it back?",
        "Restore deleted files from trash",
        "recover a file I deleted",
    ]),
    ("rate_limit", "simple", [
        "What are the API rate limits?",
        "How many API requests per minute are allowed?",
        "API request limit per minute",
        "What happens when I exceed the API rate limit?",
    ]),
    ("offline", "simple", [
        "How do I use files offline?",
        "Can I access my files without internet?",
        "make files available offline",
        "offline access to my files",
    ]),
    ("c_conflict", "complex", [
        "Explain why I get conflicted copies when editing offline and how to resolve them step by step",
        "Why do conflicted copy files appear when two devices edit the same document, and how should I resolve them?",
        "Walk me through how sync conflicts happen when editing offline and explain how to fix them",
        "Explain how the service handles edits made on two devices at the same time and how I should merge them",
    ]),
    ("c_encryption", "complex", [
        "Explain how my files are encrypted and compare customer-managed keys with the default encryption",
        "Compare the default encryption keys with customer-managed keys and explain the trade-offs for my team",
        "Walk me through how encryption works at rest and in transit, and explain when I should use customer-managed keys",
        "What is the difference between default encryption and customer-managed keys, and why would a company choose one?",
    ]),
    ("c_plans", "complex", [
        "Compare the Free, Pro and Team plans in detail and recommend which one suits a small startup",
        "Explain the differences between the Free, Pro and Team plans and recommend the best plan for a ten person startup",
        "Which plan should a small startup choose? Compare storage, limits and price in detail",
        "Analyze the pros and cons of Free versus Pro versus Team for a growing startup and recommend one",
    ]),
    ("c_migrate", "complex", [
        "Design a migration plan to move 2 TB of files from another provider and explain the trade-offs",
        "Walk me through how I should migrate two terabytes of data from another cloud provider, step by step, and explain the risks",
        "Explain how to plan a large data migration from a different provider, including rate limits and verification",
        "How should I design a migration of a very large file archive into this service, and what trade-offs should I consider?",
    ]),
    ("c_security", "complex", [
        "Analyze the security trade-offs between SMS and authenticator app two-factor authentication",
        "Compare SMS codes with authenticator apps for 2FA and explain which is more secure and why",
        "Explain why authenticator apps are considered safer than SMS two-factor authentication and when hardware keys are worth it",
        "What are the pros and cons of SMS versus app based two factor authentication? Explain in detail",
    ]),
]
