import sys

# La consola de Windows no siempre usa UTF-8; evita errores al imprimir símbolos (λ, ∇, ±)
for flujo in (sys.stdout, sys.stderr):
    if hasattr(flujo, 'reconfigure'):
        flujo.reconfigure(encoding='utf-8')
