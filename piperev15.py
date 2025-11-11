import re
import nltk
import pandas as pd
from collections import Counter, defaultdict
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from pathlib import Path
import os
import sys

# ================================================
# Downloads necessários
# ================================================
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
try:
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

stop_words = set(stopwords.words('english'))

# =====================================================
# Normalização
# =====================================================
def normalizar_sandfly(texto):
    texto = re.sub(r'\bsand\s+flies\b', 'sandfly', texto, flags=re.IGNORECASE)
    texto = re.sub(r'\bsand\s+fly\b', 'sandfly', texto, flags=re.IGNORECASE)
    texto = re.sub(r'\bsandflies\b', 'sandfly', texto, flags=re.IGNORECASE)
    return texto

# =====================================================
# Extração de artigos
# =====================================================
def extrair_artigos_completo(texto):
    artigos_raw = re.split(r'\n(?=PMID-)', texto)
    artigos = []
    for artigo in artigos_raw:
        if not artigo.strip():
            continue
        campos = defaultdict(str)
        linhas = artigo.strip().split('\n')
        chave = None
        for linha in linhas:
            if len(linha) > 5 and linha[4] == '-':
                chave = linha[:4].strip()
                valor = linha[6:].strip()
                campos[chave] += valor + ' '
            elif linha.startswith('      ') and chave:
                campos[chave] += linha.strip() + ' '
        campos['TI'] = normalizar_sandfly(campos.get('TI', '').strip())
        campos['AB'] = normalizar_sandfly(campos.get('AB', '').strip())
        artigos.append(campos)
    return artigos

def extrair_artigos(texto):
    artigos_raw = re.split(r'\n(?=PMID-)', texto)
    artigos = []
    for artigo in artigos_raw:
        linhas = artigo.strip().split('\n')
        bloco_ti, bloco_ab, buffer, tipo = [], [], '', None
        for linha in linhas:
            if linha.startswith('TI  -') or linha.startswith('AB  -'):
                if tipo and buffer:
                    (bloco_ti if tipo == 'TI' else bloco_ab).append(buffer.strip())
                tipo = linha[:2]
                buffer = linha[6:].strip()
            elif linha.startswith('      ') and tipo:
                buffer += ' ' + linha.strip()
            else:
                if tipo and buffer:
                    (bloco_ti if tipo == 'TI' else bloco_ab).append(buffer.strip())
                buffer, tipo = '', None
        if tipo and buffer:
            (bloco_ti if tipo == 'TI' else bloco_ab).append(buffer.strip())
        ti_texto = normalizar_sandfly(' '.join(bloco_ti))
        ab_texto = normalizar_sandfly(' '.join(bloco_ab))
        artigos.append((ti_texto, ab_texto))
    return artigos

# =====================================================
# Tokenização
# =====================================================
def tokenizar_e_filtrar(texto):
    tokens = word_tokenize(texto.lower(), language='english')
    return [p for p in tokens if p.isalpha() and p not in stop_words]

# =====================================================
# Contagem
# =====================================================
def contar_por_artigo(artigos):
    cont_ti, cont_ab, cont_tiab = Counter(), Counter(), Counter()
    artigos_por_palavra = defaultdict(set)
    for i, (ti, ab) in enumerate(artigos):
        tokens_ti = tokenizar_e_filtrar(ti)
        tokens_ab = tokenizar_e_filtrar(ab)
        tokens_tiab = tokens_ti + tokens_ab
        cont_ti.update(tokens_ti)
        cont_ab.update(tokens_ab)
        cont_tiab.update(tokens_tiab)
        for palavra in set(tokens_tiab):
            artigos_por_palavra[palavra].add(i)
    return cont_tiab, cont_ti, cont_ab, artigos_por_palavra

# =====================================================
# Agrupamento
# =====================================================
def agrupar_termos(frases_raw):
    grupos = {}
    atual = None
    for i, termo in enumerate(frases_raw):
        if termo == '-st':
            if i + 1 < len(frases_raw):
                chave = frases_raw[i + 1].lower()
                grupos[chave] = []
                atual = chave
        elif termo == '-so':
            if i + 1 < len(frases_raw) and atual:
                grupos[atual].append(frases_raw[i + 1].lower())
    return grupos

# =====================================================
# Utilitários
# =====================================================
def get_positional_args(argv):
    pos = [a for a in argv[1:] if not a.startswith('-')]
    return pos[:2] if len(pos) >= 2 else (pos + [None])[:2]

# =====================================================
# Função PubMed (nova)
# =====================================================
def baixar_pubmed(query, email, apikey=None):
    from Bio import Entrez
    Entrez.email = email
    if apikey:
        Entrez.api_key = apikey

    print(f"Buscando artigos para: {query} ...")
    handle = Entrez.esearch(db="pubmed", term=query, retmax=10000)
    record = Entrez.read(handle)
    handle.close()
    ids = record["IdList"]

    if not ids:
        print("Nenhum artigo encontrado.")
        return None

    print(f"{len(ids)} artigos encontrados. Baixando conteúdo...")
    handle = Entrez.efetch(db="pubmed", id=",".join(ids), rettype="medline", retmode="text")
    data = handle.read()
    handle.close()

    nome_arquivo = f"Pubmed_{query.replace(' ', '_')}.txt"
    with open(nome_arquivo, "w", encoding="utf-8") as f:
        f.write(data)

    print(f"Arquivo salvo como: {nome_arquivo}")
    return nome_arquivo

# =====================================================
# Execução principal
# =====================================================
if __name__ == "__main__":
    entrada_pos, saida_pos = get_positional_args(sys.argv)

    # ---------------------- FLAG: PUBMED ----------------------
    if "--pubmed" in sys.argv or "-p" in sys.argv:
        try:
            if "--query" in sys.argv:
                query = sys.argv[sys.argv.index("--query") + 1]
            elif "-q" in sys.argv:
                query = sys.argv[sys.argv.index("-q") + 1]
            else:
                raise ValueError("É necessário fornecer --query ou -q com o termo de busca.")
            
            if "--email" in sys.argv:
                email = sys.argv[sys.argv.index("--email") + 1]
            else:
                raise ValueError("É necessário fornecer --email para o uso da API do PubMed.")
            
            apikey = None
            if "--apikey" in sys.argv:
                apikey = sys.argv[sys.argv.index("--apikey") + 1]
            
            baixar_pubmed(query, email, apikey)
        except Exception as e:
            print(f"Erro ao buscar artigos no PubMed: {e}")
        sys.exit(0)

    import sys

    # extrai os dois primeiros args não-flag (entr, saida) de forma robusta
    entrada_pos, saida_pos = get_positional_args(sys.argv)

    # ----------------------
    # Caso: análise individual por artigo (--articles / -art)
    # ----------------------
    if '--articles' in sys.argv or '-art' in sys.argv:
        try:
            if not entrada_pos:
                raise ValueError("Forneça o arquivo de entrada (ex: entrada.txt) antes de usar --articles.")
            entrada = entrada_pos
            texto = Path(entrada).read_text(encoding='utf-8')
            artigos = extrair_artigos_completo(texto)

            base_dir = Path("PMID")
            base_dir.mkdir(exist_ok=True)

            for artigo in artigos:
                pmid = artigo.get('PMID', 'SEM_PMID').strip()
                if not pmid:
                    # tenta extrair primeiro número que pareça PMID na string completa
                    pmid = re.search(r'\d{6,9}', ' '.join(artigo.values()) ) 
                    pmid = pmid.group(0) if pmid else 'SEM_PMID'
                ti = artigo.get('TI', '')
                ab = artigo.get('AB', '')

                pasta_artigo = base_dir / pmid
                pasta_artigo.mkdir(exist_ok=True)

                tokens_ti = tokenizar_e_filtrar(ti)
                tokens_ab = tokenizar_e_filtrar(ab)
                tokens_tiab = tokens_ti + tokens_ab

                cont_ti = Counter(tokens_ti)
                cont_ab = Counter(tokens_ab)
                cont_tiab = Counter(tokens_tiab)

                dados = []
                for palavra, freq in cont_tiab.most_common():  # ordenado do mais frequente
                    dados.append([
                        palavra,
                        freq,
                        cont_ti.get(palavra, 0),
                        cont_ab.get(palavra, 0)
                    ])

                df = pd.DataFrame(dados, columns=['palavra', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab'])
                df.to_excel(pasta_artigo / f"{pmid}.xlsx", index=False)

                # Arquivo de informações extras (limpo)
                info_path = pasta_artigo / f"{pmid}_info.txt"
                with open(info_path, "w", encoding="utf-8") as f:
                    for chave, valor in artigo.items():
                        f.write(f"{chave}: {valor.strip()}\n")

            print(f"Pastas e arquivos individuais gerados em: {base_dir.resolve()}")

        except Exception as e:
            print(f"Erro na execução de --articles: {e}")

    # ----------------------
    # Caso comum: sem flags → contagem padrão
    # ----------------------
    elif len(sys.argv) == 3 and entrada_pos and saida_pos:
        main_entrada, main_saida = entrada_pos, saida_pos
        texto = Path(main_entrada).read_text(encoding='utf-8')
        artigos = extrair_artigos(texto)
        cont_tiab, cont_ti, cont_ab, artigos_por_palavra = contar_por_artigo(artigos)
        dados = []
        for palavra, freq_tiab in cont_tiab.most_common():
            freq_ti = cont_ti.get(palavra, 0)
            freq_ab = cont_ab.get(palavra, 0)
            artigos_com_palavra = len(artigos_por_palavra.get(palavra, set()))
            dados.append([palavra, freq_tiab, freq_ti, freq_ab, artigos_com_palavra])
        df = pd.DataFrame(dados, columns=['palavra', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'art'])
        df.to_excel(main_saida, index=False)
        print(f"Arquivo Excel gerado: {main_saida}")

    # ----------------------
    # Caso: agrupamento (-st/-so) sem --ws (mantém as demais palavras)
    # ----------------------
    elif ('-st' in sys.argv or '-so' in sys.argv) and not ('--ws' in sys.argv or '--wordsearch' in sys.argv):
        if not entrada_pos or not saida_pos:
            print("Forneça entrada e saída: python3 piperev14.py entrada.txt saida.xlsx -st \"termo\" -so \"sinonimo\"")
        else:
            entrada, saida = entrada_pos, saida_pos
            frases = [a for a in sys.argv[1:] if not a.startswith('-') or a in ['-st','-so']]  # pega argumentos úteis
            grupos = agrupar_termos(frases)

            texto = Path(entrada).read_text(encoding='utf-8')
            artigos = extrair_artigos(texto)
            cont_tiab, cont_ti, cont_ab, artigos_por_palavra = contar_por_artigo(artigos)

            dados = []
            for palavra, freq_tiab in cont_tiab.items():
                freq_ti = cont_ti.get(palavra, 0)
                freq_ab = cont_ab.get(palavra, 0)
                artigos_com_palavra = len(artigos_por_palavra.get(palavra, set()))
                dados.append([palavra, freq_tiab, freq_ti, freq_ab, artigos_com_palavra])
            df = pd.DataFrame(dados, columns=['palavra', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'art'])

            # aplica agrupamento, mantendo demais palavras
            for chave, sinonimos in grupos.items():
                relacionados = [chave] + sinonimos
                subset = df[df['palavra'].isin(relacionados)]
                if not subset.empty:
                    total = subset[['frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'art']].sum()
                    df = df[~df['palavra'].isin(relacionados)]
                    df = pd.concat([df, pd.DataFrame([[chave, *total]],
                                                     columns=['palavra', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'art'])])
            df = df.sort_values(by='frequencia_tiab', ascending=False).reset_index(drop=True)
            df.to_excel(saida, index=False)
            print(f"Arquivo Excel (agrupamento sem --ws) gerado: {saida}")

    # ----------------------
    # Caso: busca direta --ws (agora com parsing robusto de entrada/saida)
    # ----------------------
    elif '--ws' in sys.argv or '--wordsearch' in sys.argv:
        try:
            flag = '--wordsearch' if '--wordsearch' in sys.argv else '--ws'
            # entrada/saida: primeiros dois args não-flags (robusto)
            if not entrada_pos or not saida_pos:
                raise ValueError("Forneça entrada e saída (ex: entrada.txt saida.xlsx) junto com --ws.")
            entrada, saida = entrada_pos, saida_pos

            # frases = tudo que NÃO for o script, entrada, saida e flags padrão (mantemos tudo o que sobrar)
            reserved = {sys.argv[0], entrada, saida, flag, '--wordsearch', '--ws'}
            frases = [a for a in sys.argv[1:] if a not in reserved]

            if not frases:
                raise ValueError("Nenhum termo foi fornecido após a flag.")
            texto = Path(entrada).read_text(encoding='utf-8')
            artigos = extrair_artigos(texto)
            grupos = agrupar_termos(frases)
            if grupos:
                termos_por_grupo = {ch: [ch] + s for ch, s in grupos.items()}
                resultados = []
                for chave, termos in termos_por_grupo.items():
                    freq_ti_total = freq_ab_total = freq_tiab_total = artigos_com_termo = 0
                    for ti, ab in artigos:
                        tokens_ti = tokenizar_e_filtrar(ti)
                        tokens_ab = tokenizar_e_filtrar(ab)
                        tokens_tiab = tokens_ti + tokens_ab
                        count_ti = count_ab = count_tiab = 0
                        for term in termos:
                            count_ti += tokens_ti.count(term)
                            count_ab += tokens_ab.count(term)
                            count_tiab += tokens_tiab.count(term)
                        if count_tiab > 0:
                            artigos_com_termo += 1
                        freq_ti_total += count_ti
                        freq_ab_total += count_ab
                        freq_tiab_total += count_tiab
                    resultados.append([chave, freq_tiab_total, freq_ti_total, freq_ab_total, artigos_com_termo])
                df = pd.DataFrame(resultados, columns=['termo', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'artigos_com_termo'])
                df.to_excel(saida, index=False)
                print(f"Contagem (agrupada com --ws) finalizada: {saida}")
            else:
                # sem agrupamento, só palavras simples
                def contar_frases_especificas(artigos, frases):
                    contagens = []
                    frases_lower = [f.lower() for f in frases]
                    for frase in frases_lower:
                        freq_ti = freq_ab = artigos_com_termo = 0
                        for ti, ab in artigos:
                            tokens_ti = tokenizar_e_filtrar(ti)
                            tokens_ab = tokenizar_e_filtrar(ab)
                            tokens_tiab = tokens_ti + tokens_ab
                            freq_ti += tokens_ti.count(frase)
                            freq_ab += tokens_ab.count(frase)
                            if frase in tokens_tiab:
                                artigos_com_termo += 1
                        freq_tiab = freq_ti + freq_ab
                        contagens.append([frase, freq_tiab, freq_ti, freq_ab, artigos_com_termo])
                    return contagens
                resultados = contar_frases_especificas(artigos, frases)
                df = pd.DataFrame(resultados, columns=['termo', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'artigos_com_termo'])
                df.to_excel(saida, index=False)
                print(f"Contagem (--ws simples) finalizada: {saida}")
        except Exception as e:
            print(f"Erro: {e}")

    else:
        print("Uso padrão:")
        print("   ➤ python3 piperev15.py entrada.txt saida.xlsx")
        print("   ➤ python3 piperev15.py entrada.txt saida.xlsx -st \"termo1\" -so \"sinonimo1\"")
        print("   ➤ python3 piperev15.py entrada.txt saida.xlsx --ws \"termo1\" \"termo2\"")
        print("   ➤ python3 piperev15.py entrada.txt --articles   (gera uma pasta por PMID)")
