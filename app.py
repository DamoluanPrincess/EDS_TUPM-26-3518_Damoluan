"""Flask entry point: authentication + protected research dashboard (AIP-01)."""
import os
from urllib.parse import urljoin, urlparse

from flask import (Flask, abort, flash, redirect, render_template, request,
                   send_from_directory, url_for)
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFError, CSRFProtect
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

import config
from analysis import AnalysisError
from analysis.pipeline import load_preview, load_results, run_pipeline
from forms import LoginForm, RegisterForm
from models import User, db

app = Flask(__name__, instance_relative_config=True)
os.makedirs(app.instance_path, exist_ok=True)
app.config.update(
    SECRET_KEY=config.get_secret_key(app.instance_path),
    SQLALCHEMY_DATABASE_URI="sqlite:///" + os.path.join(app.instance_path, "app.db"),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
)

db.init_app(app)
csrf = CSRFProtect(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Please sign in to open the research dashboard."
login_manager.login_message_category = "error"
login_manager.session_protection = "strong"

with app.app_context():
    db.create_all()          # creates an EMPTY account database on first launch


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def is_safe_url(target):
    ref, test = urlparse(request.host_url), urlparse(urljoin(request.host_url, target))
    return test.scheme in ("http", "https") and ref.netloc == test.netloc


@app.context_processor
def inject_project():
    return {"cfg": config}


# ---------------- Public pages ----------------
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/about")
def about():
    return render_template("about.html", results=load_results(config))


# ---------------- Authentication ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = RegisterForm()
    if form.validate_on_submit():
        user = User(email=form.email.data.strip().lower(),
                    password_hash=generate_password_hash(form.password.data))
        try:
            db.session.add(user)
            db.session.commit()
        except IntegrityError:
            db.session.rollback()
            flash("That email is already registered. Try signing in instead.", "error")
            return render_template("register.html", form=form)
        flash("Account created! You can sign in now.", "success")
        return redirect(url_for("login"))
    return render_template("register.html", form=form)


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))
    form = LoginForm()
    if form.validate_on_submit():
        user = User.query.filter_by(email=form.email.data.strip().lower()).first()
        if user and check_password_hash(user.password_hash, form.password.data):
            login_user(user)
            nxt = request.args.get("next")
            return redirect(nxt if nxt and is_safe_url(nxt) else url_for("dashboard"))
        flash("Invalid email or password.", "error")
    return render_template("login.html", form=form)


@app.route("/logout", methods=["POST"])
def logout():
    logout_user()                                  # session ends first ...
    return redirect(url_for("signed_out"))         # ... then the confirmation page is shown


@app.route("/signed-out")
def signed_out():
    return render_template("signed_out.html")


# ---------------- Protected research views ----------------
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", results=load_results(config))


@app.route("/dataset")
@login_required
def dataset():
    return render_template("dataset.html", results=load_results(config), preview=load_preview(config))


@app.route("/run-analysis", methods=["POST"])
@login_required
def run_analysis():
    try:
        results = run_pipeline(config)
        flash(f"Analysis complete: {results['meta']['n_final']} observations analyzed "
              f"in {results['meta']['runtime_s']} s.", "success")
    except AnalysisError as exc:
        flash(str(exc), "error")
    except Exception:                                   # never expose a traceback page
        app.logger.exception("Unexpected pipeline error")
        flash("An unexpected error occurred while processing the data. See the server log for details.", "error")
    return redirect(request.form.get("back") if request.form.get("back") in ("/dashboard", "/dataset")
                    else url_for("dashboard"))


@app.route("/outputs/<kind>/<path:filename>")
@login_required
def output_file(kind, filename):
    folders = {"static": config.OUT_STATIC, "animations": config.OUT_ANIM, "tables": config.OUT_TABLES}
    if kind not in folders:
        abort(404)
    return send_from_directory(folders[kind], filename, max_age=0, as_attachment=(kind == "tables"))


# ---------------- Error handling ----------------
@app.errorhandler(CSRFError)
def csrf_error(_exc):
    flash("Your form expired or was invalid. Please try again.", "error")
    back = request.referrer
    return redirect(back if back and is_safe_url(back) else url_for("login"))


@app.errorhandler(404)
def not_found(_exc):
    return render_template("error.html", code=404, message="That page does not exist."), 404


@app.errorhandler(500)
def server_error(_exc):
    return render_template("error.html", code=500, message="Something went wrong on our side."), 500


if __name__ == "__main__":
    app.run(debug=True)
