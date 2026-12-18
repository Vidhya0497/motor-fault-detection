
import os
import hmac
import streamlit as st


def get_admin_password():
    """Read admin password from environment variables."""
    password = os.getenv("BEARING_ADMIN_PASSWORD")

    if not password:
        raise RuntimeError(
            "Admin password is not configured. "
            "Set the BEARING_ADMIN_PASSWORD environment variable."
        )

    return password


def authenticate_admin(password):
    """Verify the supplied admin password."""
    expected_password = get_admin_password()

    return hmac.compare_digest(
        str(password),
        expected_password
    )


def set_role(role):
    """Store the authenticated role in Streamlit session state."""
    if role not in ("User", "Admin"):
        raise ValueError("Invalid role.")

    st.session_state["role"] = role


def get_role():
    """Return the current session role."""
    return st.session_state.get("role")


def logout():
    """Clear the current login session."""
    st.session_state.pop("role", None)
    st.session_state.pop("admin_authenticated", None)


def require_role(required_role):
    """Prevent users from accessing pages outside their role."""
    current_role = get_role()

    if current_role != required_role:
        st.error("Access denied. Please log in with the appropriate role.")
        st.stop()
