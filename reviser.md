# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------

----> settings.py
@model_validator is used in this class implementation to run a function that validates the ENV variables before even starting the application, following the fail early strategy to waste less time

# -----------------------------------------------------------------------------
# CONTRACTS
# -----------------------------------------------------------------------------

----> vector_store_contract.py, llm_contract.py, embedding_contract.py
Uses ABC (abstract base class) module of python to define abstract base classes and abstract methods that will be overridden by real implementations in the derived classes


# -----------------------------------------------------------------------------
# CORE
# -----------------------------------------------------------------------------




# -----------------------------------------------------------------------------
# PROVIDERS
# -----------------------------------------------------------------------------