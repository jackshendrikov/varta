# ruff: noqa: E501  # inline-стилі листа неможливо переносити: поштові клієнти ламають розмітку
from html import escape
from string import Template
from typing import Final

LOGO_CID: Final = "varta-mark"

_LOGIN_HTML: Final = Template(
    """<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="supported-color-schemes" content="light dark">
<title>Код входу до Varta</title>
<style>
  @media (prefers-color-scheme: dark) {
    .page { background-color: #0b1416 !important; }
    .card { background-color: #12201f !important; border-color: #24403e !important; }
    .rule { border-top-color: #24403e !important; }
    .strong { color: #e6f2f1 !important; }
    .muted { color: #9db5b3 !important; }
    .code { background-color: #0b1416 !important; border-color: #24403e !important; color: #5bfff8 !important; }
  }
  @media (max-width: 480px) {
    .pad { padding: 24px 20px !important; }
    .code { font-size: 28px !important; letter-spacing: 6px !important; }
  }
</style>
</head>
<body class="page" style="margin:0;padding:0;background-color:#f2f6f6;">
<div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent;">Ваш код входу: $code. Діє $minutes хв.</div>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" class="page" style="background-color:#f2f6f6;">
<tr><td align="center" style="padding:32px 12px;">
<table role="presentation" width="560" cellpadding="0" cellspacing="0" border="0" class="card" style="width:100%;max-width:560px;background-color:#ffffff;border:1px solid #dfe8e7;border-radius:12px;">
<tr><td class="pad" style="padding:32px 36px 8px 36px;">
<table role="presentation" cellpadding="0" cellspacing="0" border="0"><tr>
<td style="padding-right:12px;"><img src="cid:$cid" width="44" height="44" alt="Varta" style="display:block;width:44px;height:44px;border:0;border-radius:10px;"></td>
<td class="strong" style="font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;font-size:22px;font-weight:700;color:#03292d;letter-spacing:0.2px;">Varta</td>
</tr></table>
</td></tr>
<tr><td class="pad" style="padding:20px 36px 4px 36px;font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
<h1 class="strong" style="margin:0 0 12px 0;font-size:24px;line-height:32px;font-weight:700;color:#03292d;">Код для входу</h1>
<p class="muted" style="margin:0;font-size:16px;line-height:24px;color:#41575a;">Введіть цей код на сторінці входу, щоб підтвердити свою електронну пошту. Код одноразовий і діє $minutes хв.</p>
</td></tr>
<tr><td class="pad" align="center" style="padding:24px 36px;">
<div class="code" style="display:block;padding:18px 12px;border:1px solid #cfe3e1;border-radius:10px;background-color:#eef7f6;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,'Courier New',monospace;font-size:34px;line-height:40px;font-weight:700;letter-spacing:10px;text-align:center;color:#03292d;">$code</div>
</td></tr>
<tr><td class="pad" style="padding:0 36px 28px 36px;font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
<p class="strong" style="margin:0 0 8px 0;font-size:14px;line-height:22px;font-weight:600;color:#03292d;">Нікому не повідомляйте цей код. Команда Varta ніколи не просить його.</p>
<p class="muted" style="margin:0;font-size:14px;line-height:22px;color:#41575a;">Якщо ви не запитували код, просто проігноруйте цей лист: без коду ніхто не зможе увійти до вашого облікового запису.</p>
</td></tr>
<tr><td class="pad rule" style="padding:20px 36px 28px 36px;border-top:1px solid #e6eeed;font-family:-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
<p class="muted" style="margin:0 0 4px 0;font-size:12px;line-height:18px;color:#6a7f81;">Varta · оцінювання ризиків неконкурентних публічних закупівель на основі даних Prozorro.</p>
<p class="muted" style="margin:0;font-size:12px;line-height:18px;color:#6a7f81;">Лист створено автоматично, відповідати на нього не потрібно.</p>
</td></tr>
</table>
</td></tr>
</table>
</body>
</html>
"""
)


def render_login_html(code: str, minutes: int) -> str:
    """Збирає HTML листа з кодом входу; усі підстановки екрануються."""
    return _LOGIN_HTML.substitute(code=escape(code), minutes=minutes, cid=LOGO_CID)
