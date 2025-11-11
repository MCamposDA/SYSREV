import re
import nltk
import pandas as pd
from collections import Counter, defaultdict
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from pathlib import Path
import argparse
import sys

# ------------------------------------------------------------
# NLTK resources (download if missing)
# ------------------------------------------------------------
try:
    nltk.data.find('tokenizers/punkt')
except Exception:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except Exception:
    nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))

# ------------------------------------------------------------
# Mapeamento de espécies (sinonímias / nomes antigos -> atuais)
# ------------------------------------------------------------
MAPEAMENTO_ESPECIES = {
    r'\bsand\s+flies\b': 'sandfly',
    r'\bsand\s+fly\b': 'sandfly',
    r'\bsandflies\b': 'sandfly',
    r'\bFlebotomus\s+flaviscutellatus\b': 'Bichromomyia flaviscutellata',
    r'\bLutzomyia\s+flaviscutellata\b': 'Bichromomyia flaviscutellata',
    r'\bPhlebotomus\s+anthophorus\b': 'Dampfomyia anthophora',
    r'\bLutzomyia\s+anthophora\b': 'Dampfomyia anthophora',
    r'\bLutzomyia\s+walkeri\b': 'Evandromyia walkeri',
    r'\bLutzomyia\s+umbratilis\b': 'Nyssomia umbratilis',
    r'\bMicropygomyia\s+firmatoi\b': 'Expapillata firmatoi',
    r'\bMicropygomyia\s+cerradincola\b': 'Expapillata cerradincola',
    r'\bPhlebotomus\s+cruciatus\b': 'Lutzomyia cruciata',
    r'\bPhlebotomus\s+longipalpis\b': 'Lutzomyia longipalpis',
    r'\bPhlebotomus\s+gomezi\b': 'Lutzomyia gomezi',
    r'\bPhlebotomus\s+hartmanni\b': 'Lutzomyia hartmanni',
    r'\bPhlebotomus\s+peruensis\b': 'Lutzomyia peruensis',
    r'\bLutzomyia\s+venezuelensis\b': 'Lutzomyia venezuelensis',
    r'\bPhlebotomus\s+migonei\b': 'Migonemyia migonei',
    r'\bLutzomyia\s+migonei\b': 'Migonemyia migonei',
    r'\bPhlebotomus\s+intermedius\b': 'Nyssomyia intermedia',
    r'\bLutzomyia\s+intermedius\b': 'Nyssomyia intermedia',
    r'\bLutzomyia\s+verrucarum\b': 'Pintomyia verrucarum',
    r'\bLutzomyia\s+torvida\b': 'Pintomyia torvida',
    r'\bLutzomyia\s+sauroida\b': 'Pintomyia sauroida',
    r'\bLutzomyia\s+serrana\b': 'Pintomyia serrana',
    r'\bLutzomyia\s+calcarata\b': 'Pressatia calcarata',
    r'\bLutzomyia\s+camposi\b': 'Pressatia camposi',
    r'\bLutzomyia\s+choti\b': 'Pressatia choti',
    r'\bLutzomyia\s+duncanae\b': 'Pressatia duncanae',
    r'\bLutzomyia\s+dysponeta\b': 'Pressatia dysponeta',
    r'\bLutzomyia\s+equatorialis\b': 'Pressatia equatorialis',
    r'\bLutzomyia\s+triacantha\b': 'Pressatia triacantha',
    r'\bLutzomyia\s+trispinosa\b': 'Pressatia trispinosa',
    r'\bLutzomyia\s+abonnenci\b': 'Psathyromyia abonnenci',
    r'\bLutzomyia\s+aragaoi\b': 'Psathyromyia aragaoi',
    r'\bLutzomyia\s+dendrophyla\b': 'Psathyromyia dendrophyla',
    r'\bLutzomyia\s+carpenteri\b': 'Psathyromyia carpenteri',
    r'\bLutzomyia\s+campbelli\b': 'Psathyromyia campbelli',
    r'\bLutzomyia\s+inflata\b': 'Psathyromyia inflata',
    r'\bLutzomyia\s+lanei\b': 'Psathyromyia lanei',
    r'\bLutzomyia\s+lerayi\b': 'Psathyromyia lerayi',
    r'\bPhlebotomus\s+limai\b': 'Psathyromyia limai',
    r'\bPhlebotomus\s+bigeniculatus\b': 'Psathyromyia bigeniculata',
    r'\bLutzomyia\s+amazonensis\b': 'Psychodopygus amazonensis',
    r'\bLutzomyia\s+souzacastroi\b': 'Psathyromyia souzacastroi',
    r'\bLutzomyia\s+ribeirensis\b': 'Psathyromyia ribeirensis',
    r'\bLutzomyia\s+pascalei\b': 'Psathyromyia pascalei',
    r'\bLutzomyia\s+texana\b': 'Psathyromyia texana',
    r'\bLutzomyia\s+hirsuta\s+hirsuta\b': 'Psychodopygus hirsutus hirsutus',
    r'\bLutzomyia\s+hirsuta\s+nicaraguensis\b': 'Psychodopygus hirsuta nicaraguensis',
    r'\bLutzomyia\s+carrerai\s+carrerai\b': 'Psychodopygus carrerai carrerai',
    r'\bLutzomyia\s+carrerai\s+thula\b': 'Psychodopygus thula',
    r'\bTrichophoromyia\s+octavioi\b': 'Trichophoromyia rostrans',
    r'\bDampfomyia\s+steatopyga\b': 'Dampfomyia steatopyga',
    r'\bDampfomyia\s+vesicifera\b': 'Dampfomyia vesicifera',
    r'\bDampfomyia\s+vespertilionis\b': 'Dampfomyia vespertilionis',
    r'\bDampfomyia\s+viriosa\b': 'Dampfomyia viriosa',
    r'\bDampfomyia\s+zeledoni\b': 'Dampfomyia zeledoni',
    r'\bDeanemyia\s+appendiculata\b': 'Deanemyia appendiculata',
    r'\bDeanemyia\s+derelicta\b': 'Deanemyia derelicta',
    r'\bDeanemyia\s+maruaga\b': 'Deanemyia maruaga',
    r'\bDeanemyia\s+ramirezi\b': 'Deanemyia ramirezi',
    r'\bDeanemyia\s+samueli\b': 'Deanemyia samueli',
    r'\bEdentomyia\s+piauiensis\b': 'Edentomyia piauiensis',
    r'\bEvandromyia\s+aldafalcaoae\b': 'Evandromyia aldafalcaoae',
    r'\bEvandromyia\s+andersoni\b': 'Evandromyia andersoni',
    r'\bEvandromyia\s+apurinan\b': 'Evandromyia apurinan',
    r'\bEvandromyia\s+bacula\b': 'Evandromyia bacula',
    r'\bEvandromyia\s+bahiensis\b': 'Evandromyia bahiensis',
    r'\bEvandromyia\s+begonae\b': 'Evandromyia begonae',
    r'\bEvandromyia\s+bourrouli\b': 'Evandromyia bourrouli',
    r'\bEvandromyia\s+brachyphalla\b': 'Evandromyia brachyphalla',
    r'\bEvandromyia\s+callipyga\b': 'Evandromyia callipyga',
    r'\bEvandromyia\s+carmelinoi\b': 'Evandromyia carmelinoi',
    r'\bEvandromyia\s+correalimai\b': 'Evandromyia correalimai',
    r'\bEvandromyia\s+cortelezzii\b': 'Evandromyia cortelezzii',
    r'\bEvandromyia\s+corumbaensis\b': 'Evandromyia corumbaensis',
    r'\bEvandromyia\s+costalimai\b': 'Evandromyia costalimai',
    r'\bEvandromyia\s+dubitans\b': 'Evandromyia dubitans',
    r'\bEvandromyia\s+edwardsi\b': 'Evandromyia edwardsi',
    r'\bEvandromyia\s+evandroi\b': 'Evandromyia evandroi',
    r'\bEvandromyia\s+gaucha\b': 'Evandromyia gaucha',
    r'\bEvandromyia\s+georgii\b': 'Evandromyia georgii',
    r'\bEvandromyia\s+grimaldii\b': 'Evandromyia grimaldii',
    r'\bEvandromyia\s+hashiguchii\b': 'Evandromyia hashiguchii',
    r'\bEvandromyia\s+infraspinosa\b': 'Evandromyia infraspinosa',
    r'\bEvandromyia\s+inpai\b': 'Evandromyia inpai',
    r'\bEvandromyia\s+ledezmaae\b': 'Evandromyia ledezmaae',
    r'\bEvandromyia\s+lenti\b': 'Evandromyia lenti',
    r'\bEvandromyia\s+monstruosa\b': 'Evandromyia monstruosa',
    r'\bEvandromyia\s+orcyi\b': 'Evandromyia orcyi',
    r'\bEvandromyia\s+petropolitana\b': 'Evandromyia petropolitana',
    r'\bEvandromyia\s+pinottii\b': 'Evandromyia pinottii',
    r'\bEvandromyia\s+rupicola\b': 'Evandromyia rupicola',
    r'\bEvandromyia\s+sallesi\b': 'Evandromyia sallesi',
    r'\bEvandromyia\s+saulensis\b': 'Evandromyia saulensis',
    r'\bEvandromyia\s+sericea\b': 'Evandromyia sericea',
    r'\bEvandromyia\s+sipani\b': 'Evandromyia sipani',
    r'\bEvandromyia\s+spelunca\b': 'Evandromyia spelunca',
    r'\bEvandromyia\s+tarapacaensis\b': 'Evandromyia tarapacaensis',
    r'\bEvandromyia\s+teratodes\b': 'Evandromyia teratodes',
    r'\bEvandromyia\s+termitophila\b': 'Evandromyia termitophila',
    r'\bEvandromyia\s+tupynambai\b': 'Evandromyia tupynambai',
    r'\bEvandromyia\s+tylophalla\b': 'Evandromyia tylophalla',
    r'\bEvandromyia\s+williamsi\b': 'Evandromyia williamsi',
    r'\bEvandromyia\s+wilsoni\b': 'Evandromyia wilsoni',
    r'\bHertigia\s+hertigi\b': 'Hertigia hertigi',
    r'\bLutzomyia\s+adamsi\b': 'Lutzomyia adamsi',
    r'\bLutzomyia\s+alencari\b': 'Lutzomyia alencari',
    r'\bLutzomyia\s+almerioi\b': 'Lutzomyia almerioi',
    r'\bLutzomyia\s+amarali\b': 'Lutzomyia amarali',
    r'\bLutzomyia\s+araracuarensis\b': 'Lutzomyia araracuarensis',
    r'\bLutzomyia\s+ayacuchensis\b': 'Lutzomyia ayacuchensis',
    r'\bLutzomyia\s+battistinii\b': 'Lutzomyia battistinii',
    r'\bLutzomyia\s+bicornuta\b': 'Lutzomyia bicornuta',
    r'\bLutzomyia\s+bifoliata\b': 'Lutzomyia bifoliata',
    r'\bLutzomyia\s+blancasi\b': 'Lutzomyia blancasi',
    r'\bLutzomyia\s+botella\b': 'Lutzomyia botella',
    r'\bLutzomyia\s+caballeroi\b': 'Lutzomyia caballeroi',
    r'\bLutzomyia\s+caceresi\b': 'Lutzomyia caceresi',
    r'\bLutzomyia\s+caligata\b': 'Lutzomyia caligata',
    r'\bLutzomyia\s+carvalhoi\b': 'Lutzomyia carvalhoi',
    r'\bLutzomyia\s+castanea\b': 'Lutzomyia castanea',
    r'\bLutzomyia\s+castroi\b': 'Lutzomyia castroi',
    r'\bLutzomyia\s+cavernicola\b': 'Lutzomyia cavernicola',
    r'\bLutzomyia\s+ceferinoi\b': 'Lutzomyia ceferinoi',
    r'\bLutzomyia\s+chavinensis\b': 'Lutzomyia chavinensis',
    r'\bLutzomyia\s+chotensis\b': 'Lutzomyia chotensis',
    r'\bLutzomyia\s+cirrita\b': 'Lutzomyia cirrita',
    r'\bLutzomyia\s+cruzi\b': 'Lutzomyia cruzi',
    r'\bLutzomyia\s+cultellata\b': 'Lutzomyia cultellata',
    r'\bLutzomyia\s+diabolica\b': 'Lutzomyia diabolica',
    r'\bLutzomyia\s+dispar\b': 'Lutzomyia dispar',
    r'\bLutzomyia\s+elizabethrangelae\b': 'Lutzomyia elizabethrangelae',
    r'\bLutzomyia\s+erwindonaldoi\b': 'Lutzomyia erwindonaldoi',
    r'\bLutzomyia\s+evangelistai\b': 'Lutzomyia evangelistai',
    r'\bLutzomyia\s+falcata\b': 'Lutzomyia falcata',
    r'\bLutzomyia\s+falquetoi\b': 'Lutzomyia falquetoi',
    r'\bLutzomyia\s+flabellata\b': 'Lutzomyia flabellata',
    r'\bLutzomyia\s+fonsecai\b': 'Lutzomyia fonsecai',
    r'\bLutzomyia\s+forattinii\b': 'Lutzomyia forattinii',
    r'\bLutzomyia\s+galatiae\b': 'Lutzomyia galatiae',
    r'\bLutzomyia\s+gaminarai\b': 'Lutzomyia gaminarai',
    r'\bLutzomyia\s+gonzaloi\b': 'Lutzomyia gonzaloi',
    r'\bLutzomyia\s+guderiani\b': 'Lutzomyia guderiani',
    r'\bLutzomyia\s+herreri\b': 'Lutzomyia herreri',
    r'\bLutzomyia\s+ignacioi\b': 'Lutzomyia ignacioi',
    r'\bLutzomyia\s+imperatrix\b': 'Lutzomyia imperatrix',
    r'\bLutzomyia\s+infusca\b': 'Lutzomyia infusca',
    r'\bLutzomyia\s+ischnacantha\b': 'Lutzomyia ischnacantha',
    r'\bLutzomyia\s+ischyracantha\b': 'Lutzomyia ischyracantha',
    r'\bLutzomyia\s+kirigetiensis\b': 'Lutzomyia kirigetiensis',
    r'\bLutzomyia\s+larensis\b': 'Lutzomyia larensis',
    r'\bLutzomyia\s+legerae\b': 'Lutzomyia legerae',
    r'\bLutzomyia\s+lichyi\b': 'Lutzomyia lichyi',
    r'\bLutzomyia\s+maesi\b': 'Lutzomyia maesi',
    r'\bLutzomyia\s+manciola\b': 'Lutzomyia manciola',
    r'\bLutzomyia\s+marinkellei\b': 'Lutzomyia marinkellei',
    r'\bLutzomyia\s+matiasi\b': 'Lutzomyia matiasi',
    r'\bLutzomyia\s+monzonensis\b': 'Lutzomyia monzonensis',
    r'\bLutzomyia\s+munaypata\b': 'Lutzomyia munaypata',
    r'\bLutzomyia\s+noguchii\b': 'Lutzomyia noguchii',
    r'\bLutzomyia\s+osornoi\b': 'Lutzomyia osornoi',
    r'\bLutzomyia\s+pallidithorax\b': 'Lutzomyia pallidithorax',
    r'\bLutzomyia\s+pescei\b': 'Lutzomyia pescei',
    r'\bLutzomyia\s+ponsi\b': 'Lutzomyia ponsi',
    r'\bLutzomyia\s+pseudolongipalpis\b': 'Lutzomyia pseudolongipalpis',
    r'\bLutzomyia\s+quillabamba\b': 'Lutzomyia quillabamba',
    r'\bLutzomyia\s+renei\b': 'Lutzomyia renei',
    r'\bLutzomyia\s+rispaili\b': 'Lutzomyia rispaili',
    r'\bLutzomyia\s+sanguinaria\b': 'Lutzomyia sanguinaria',
    r'\bLutzomyia\s+scorzai\b': 'Lutzomyia scorzai',
    r'\bLutzomyia\s+sherlocki\b': 'Lutzomyia sherlocki',
    r'\bLutzomyia\s+souzalopesi\b': 'Lutzomyia souzalopesi',
    r'\bLutzomyia\s+spathotrichia\b': 'Lutzomyia spathotrichia',
    r'\bLutzomyia\s+strictivilla\b': 'Lutzomyia strictivilla',
    r'\bLutzomyia\s+tanyopsis\b': 'Lutzomyia tanyopsis',
    r'\bLutzomyia\s+tejadai\b': 'Lutzomyia tejadai',
    r'\bLutzomyia\s+tolimensis\b': 'Lutzomyia tolimensis',
    r'\bLutzomyia\s+tortura\b': 'Lutzomyia tortura',
    r'\bLutzomyia\s+vargasi\b': 'Lutzomyia vargasi',
    r'\bLutzomyia\s+velezi\b': 'Lutzomyia velezi',
    r'\bLutzomyia\s+wattsi\b': 'Lutzomyia wattsi',
    r'\bMartinsmyia\s+alphabetica\b': 'Martinsmyia alphabetica',
    r'\bMartinsmyia\s+brisolai\b': 'Martinsmyia brisolai',
    r'\bMartinsmyia\s+cipoensis\b': 'Martinsmyia cipoensis',
    r'\bMartinsmyia\s+gaspaviannai\b': 'Martinsmyia gaspaviannai',
    r'\bMartinsmyia\s+minasensis\b': 'Martinsmyia minasensis',
    r'\bMartinsmyia\s+mollinedoi\b': 'Martinsmyia mollinedoi',
    r'\bMartinsmyia\s+oliveirai\b': 'Martinsmyia oliveirai',
    r'\bMartinsmyia\s+pisuquia\b': 'Martinsmyia pisuquia',
    r'\bMartinsmyia\s+quadrispinosa\b': 'Martinsmyia quadrispinosa',
    r'\bMartinsmyia\s+reginae\b': 'Martinsmyia reginae',
    r'\bMartinsmyia\s+waltoni\b': 'Martinsmyia waltoni',
    r'\bMicropygomyia\s+absonodonta\b': 'Micropygomyia absonodonta',
    r'\bMicropygomyia\s+acanthopharynx\b': 'Micropygomyia acanthopharynx',
    r'\bMicropygomyia\s+ancashensis\b': 'Micropygomyia ancashensis',
    r'\bMicropygomyia\s+apache\b': 'Micropygomyia apache',
    r'\bMicropygomyia\s+atroclavata\b': 'Micropygomyia atroclavata',
    r'\bMicropygomyia\s+brandaoi\b': 'Micropygomyia brandaoi',
    r'\bMicropygomyia\s+californica\b': 'Micropygomyia californica',
    r'\bMicropygomyia\s+capixaba\b': 'Micropygomyia capixaba',
    r'\bMicropygomyia\s+cayennensis\b': 'Micropygomyia cayennensis',
    r'\bMicropygomyia\s+chassigneti\b': 'Micropygomyia chassigneti',
    r'\bMicropygomyia\s+chiapanensis\b': 'Micropygomyia chiapanensis',
    r'\bMicropygomyia\s+ctenidophora\b': 'Micropygomyia ctenidophora',
    r'\bMicropygomyia\s+cubensis\b': 'Micropygomyia cubensis',
    r'\bMicropygomyia\s+dereuri\b': 'Micropygomyia dereuri',
    r'\bMicropygomyia\s+dorafeliciangeliae\b': 'Micropygomyia dorafeliciangeliae',
    r'\bMicropygomyia\s+duppyorum\b': 'Micropygomyia duppyorum',
    r'\bMicropygomyia\s+durani\b': 'Micropygomyia durani',
    r'\bMicropygomyia\s+echinatopharynx\b': 'Micropygomyia echinatopharynx',
    r'\bMicropygomyia\s+farilli\b': 'Micropygomyia farilli',
    r'\bMicropygomyia\s+ferreirana\b': 'Micropygomyia ferreirana',
    r'\bMicropygomyia\s+hardisoni\b': 'Micropygomyia hardisoni',
    r'\bMicropygomyia\s+huacalquensis\b': 'Micropygomyia huacalquensis',
    r'\bMicropygomyia\s+lewisi\b': 'Micropygomyia lewisi',
    r'\bMicropygomyia\s+longipennis\b': 'Micropygomyia longipennis',
    r'\bMicropygomyia\s+machupicchu\b': 'Micropygomyia machupicchu',
    r'\bMicropygomyia\s+mangabeirana\b': 'Micropygomyia mangabeirana',
    r'\bMicropygomyia\s+micropyga\b': 'Micropygomyia micropyga',
    r'\bMicropygomyia\s+oppidana\b': 'Micropygomyia oppidana',
    r'\bMicropygomyia\s+oswaldoi\b': 'Micropygomyia oswaldoi',
    r'\bMicropygomyia\s+paterna\b': 'Micropygomyia paterna',
    r'\bMicropygomyia\s+peresi\b': 'Micropygomyia peresi',
    r'\bMicropygomyia\s+petari\b': 'Micropygomyia petari',
    r'\bMicropygomyia\s+pilosa\b': 'Micropygomyia pilosa',
    r'\bMicropygomyia\s+pratti\b': 'Micropygomyia pratti',
    r'\bMicropygomyia\s+pusilla\b': 'Micropygomyia pusilla',
    r'\bMicropygomyia\s+quechua\b': 'Micropygomyia quechua',
    r'\bMicropygomyia\s+quinquefer\b': 'Micropygomyia quinquefer',
    r'\bMicropygomyia\s+rorotaensis\b': 'Micropygomyia rorotaensis',
    r'\bMicropygomyia\s+saccai\b': 'Micropygomyia saccai',
    r'\bMicropygomyia\s+schreiberi\b': 'Micropygomyia schreiberi',
    r'\bMicropygomyia\s+stewarti\b': 'Micropygomyia stewarti',
    r'\bMicropygomyia\s+trinidadensis\b': 'Micropygomyia trinidadensis',
    r'\bMicropygomyia\s+venezuelensis\b': 'Micropygomyia venezuelensis',
    r'\bMicropygomyia\s+vexator\b': 'Micropygomyia vexator',
    r'\bMicropygomyia\s+villelai\b': 'Micropygomyia villelai',
    r'\bMicropygomyia\s+vindicator\b': 'Micropygomyia vindicator',
    r'\bMicropygomyia\s+vonatzingeni\b': 'Micropygomyia vonatzingeni',
    r'\bMicropygomyia\s+wirthi\b': 'Micropygomyia wirthi',
    r'\bMicropygomyia\s+xerophila\b': 'Micropygomyia xerophila',
    r'\bMicropygomyia\s+yencanensis\b': 'Micropygomyia yencanensis',
    r'\bMicropygomyia\s+zikani\b': 'Micropygomyia zikani',
    r'\bMigonemyia\s+bursiformis\b': 'Migonemyia bursiformis',
    r'\bMigonemyia\s+cerqueirai\b': 'Migonemyia cerqueirai',
    r'\bMigonemyia\s+gorbitzi\b': 'Migonemyia gorbitzi',
    r'\bMigonemyia\s+moucheti\b': 'Migonemyia moucheti',
    r'\bMigonemyia\s+rabelloi\b': 'Migonemyia rabelloi',
    r'\bMigonemyia\s+vaniae\b': 'Migonemyia vaniae',
    r'\bNyssomyia\s+anduzei\b': 'Nyssomyia anduzei',
    r'\bNyssomyia\s+antunesi\b': 'Nyssomyia antunesi',
    r'\bNyssomyia\s+bibinae\b': 'Nyssomyia bibinae',
    r'\bNyssomyia\s+delsionatali\b': 'Nyssomyia delsionatali',
    r'\bNyssomyia\s+edentula\b': 'Nyssomyia edentula',
    r'\bNyssomyia\s+elongata\b': 'Nyssomyia elongata',
    r'\bNyssomyia\s+fraihai\b': 'Nyssomyia fraihai',
    r'\bNyssomyia\s+hernandezi\b': 'Nyssomyia hernandezi',
    r'\bNyssomyia\s+neivai\b': 'Nyssomyia neivai',
    r'\bNyssomyia\s+richardwardi\b': 'Nyssomyia richardwardi',
    r'\bNyssomyia\s+shawi\b': 'Nyssomyia shawi',
    r'\bNyssomyia\s+singularis\b': 'Nyssomyia singularis',
    r'\bNyssomyia\s+sylvicola\b': 'Nyssomyia sylvicola',
    r'\bNyssomyia\s+trapidoi\b': 'Nyssomyia trapidoi',
    r'\bNyssomyia\s+umbratilis\b': 'Nyssomyia umbratilis',
    r'\bNyssomyia\s+urbinattii\b': 'Nyssomyia urbinattii',
    r'\bNyssomyia\s+whitmani\b': 'Nyssomyia whitmani',
    r'\bNyssomyia\s+ylephiletor\b': 'Nyssomyia ylephiletor',
    r'\bNyssomyia\s+yuilli\b': 'Nyssomyia yuilli',
    r'\bOligodontomyia\s+isopsi\b': 'Oligodontomyia isopsi',
    r'\bOligodontomyia\s+oligodonta\b': 'Oligodontomyia oligodonta',
    r'\bOligodontomyia\s+toroensis\b': 'Oligodontomyia toroensis',
    r'\bPintomyia\s+adiketis\b': 'Pintomyia adiketis',
    r'\bPintomyia\s+amilcari\b': 'Pintomyia amilcari',
    r'\bPintomyia\s+andina\b': 'Pintomyia andina',
    r'\bPintomyia\s+antioquiensis\b': 'Pintomyia antioquiensis',
    r'\bPintomyia\s+aulari\b': 'Pintomyia aulari',
    r'\bPintomyia\s+bianchigalatiae\b': 'Pintomyia bianchigalatiae',
    r'\bPintomyia\s+boliviana\b': 'Pintomyia boliviana',
    r'\bPintomyia\s+bolontikui\b': 'Pintomyia bolontikui',
    r'\bPintomyia\s+brazilorum\b': 'Pintomyia brazilorum',
    r'\bPintomyia\s+cajamarcensis\b': 'Pintomyia cajamarcensis',
    r'\bPintomyia\s+christenseni\b': 'Pintomyia christenseni',
    r'\bPintomyia\s+christophei\b': 'Pintomyia christophei',
    r'\bPintomyia\s+columbiana\b': 'Pintomyia columbiana',
    r'\bPintomyia\s+damascenoi\b': 'Pintomyia damascenoi',
    r'\bPintomyia\s+deorsa\b': 'Pintomyia deorsa',
    r'\bPintomyia\s+diamantinensis\b': 'Pintomyia diamantinensis',
    r'\bPintomyia\s+diazi\b': 'Pintomyia diazi',
    r'\bPintomyia\s+disiuncta\b': 'Pintomyia disiuncta',
    r'\bPintomyia\s+dissimilis\b': 'Pintomyia dissimilis',
    r'\bPintomyia\s+dominicana\b': 'Pintomyia dominicana',
    r'\bPintomyia\s+emberai\b': 'Pintomyia emberai',
    r'\bPintomyia\s+evansi\b': 'Pintomyia evansi',
    r'\bPintomyia\s+falcaorum\b': 'Pintomyia falcaorum',
    r'\bPintomyia\s+filipalpis\b': 'Pintomyia filipalpis',
    r'\bPintomyia\s+fischeri\b': 'Pintomyia fischeri',
    r'\bPintomyia\s+gibsoni\b': 'Pintomyia gibsoni',
    r'\bPintomyia\s+gruta\b': 'Pintomyia gruta',
    r'\bPintomyia\s+guilvardae\b': 'Pintomyia guilvardae',
    r'\bPintomyia\s+itza\b': 'Pintomyia itza',
    r'\bPintomyia\s+killickorum\b': 'Pintomyia killickorum',
    r'\bPintomyia\s+kuscheli\b': 'Pintomyia kuscheli',
    r'\bPintomyia\s+limafalcaoae\b': 'Pintomyia limafalcaoae',
    r'\bPintomyia\s+longiflocosa\b': 'Pintomyia longiflocosa',
    r'\bPintomyia\s+mamedei\b': 'Pintomyia mamedei',
    r'\bPintomyia\s+maracayensis\b': 'Pintomyia maracayensis',
    r'\bPintomyia\s+maranonensis\b': 'Pintomyia maranonensis',
    r'\bPintomyia\s+miocena\b': 'Pintomyia miocena',
    r'\bPintomyia\s+misionensis\b': 'Pintomyia misionensis',
    r'\bPintomyia\s+monticola\b': 'Pintomyia monticola',
    r'\bPintomyia\s+moralesi\b': 'Pintomyia moralesi',
    r'\bPintomyia\s+nadiae\b': 'Pintomyia nadiae',
    r'\bPintomyia\s+naiffi\b': 'Pintomyia naiffi',
    r'\bPintomyia\s+nevesi\b': 'Pintomyia nevesi',
    r'\bPintomyia\s+novoae\b': 'Pintomyia novoae',
    r'\bPintomyia\s+nuneztovari\b': 'Pintomyia nuneztovari',
    r'\bPintomyia\s+odax\b': 'Pintomyia odax',
    r'\bPintomyia\s+oresbia\b': 'Pintomyia oresbia',
    r'\bPintomyia\s+orestes\b': 'Pintomyia orestes',
    r'\bPintomyia\s+ottolinai\b': 'Pintomyia ottolinai',
    r'\bPintomyia\s+ovallesi\b': 'Pintomyia ovallesi',
    r'\bPintomyia\s+pacae\b': 'Pintomyia pacae',
    r'\bPintomyia\s+paleopestis\b': 'Pintomyia paleopestis',
    r'\bPintomyia\s+paleotownsendi\b': 'Pintomyia paleotownsendi',
    r'\bPintomyia\s+paleotrichia\b': 'Pintomyia paleotrichia',
    r'\bPintomyia\s+pessoai\b': 'Pintomyia pessoai',
    r'\bPintomyia\s+pia\b': 'Pintomyia pia',
    r'\bPintomyia\s+piedraferroi\b': 'Pintomyia piedraferroi',
    r'\bPintomyia\s+quasitownsendi\b': 'Pintomyia quasitownsendi',
    r'\bPintomyia\s+rangeliana\b': 'Pintomyia rangeliana',
    r'\bPintomyia\s+reclusa\b': 'Pintomyia reclusa',
    r'\bPintomyia\s+robusta\b': 'Pintomyia robusta',
    r'\bPintomyia\s+salomoni\b': 'Pintomyia salomoni',
    r'\bPintomyia\s+spinicrassa\b': 'Pintomyia spinicrassa',
    r'\bPintomyia\s+suapiensis\b': 'Pintomyia suapiensis',
    r'\bPintomyia\s+succini\b': 'Pintomyia succini',
    r'\bPintomyia\s+tihuiliensis\b': 'Pintomyia tihuiliensis',
    r'\bPintomyia\s+tocaniensis\b': 'Pintomyia tocaniensis',
    r'\bPintomyia\s+torrealbai\b': 'Pintomyia torrealbai',
    r'\bPintomyia\s+torresi\b': 'Pintomyia torresi',
    r'\bPintomyia\s+townsendi\b': 'Pintomyia townsendi',
    r'\bPintomyia\s+valderramai\b': 'Pintomyia valderramai',
    r'\bPintomyia\s+youngi\b': 'Pintomyia youngi',
    r'\bPsathyromyia\s+abunaensis\b': 'Psathyromyia abunaensis',
    r'\bPsathyromyia\s+aclydifera\b': 'Psathyromyia aclydifera',
    r'\bPsathyromyia\s+antezanai\b': 'Psathyromyia antezanai',
    r'\bPsathyromyia\s+baratai\b': 'Psathyromyia baratai',
    r'\bPsathyromyia\s+barretti\b': 'Psathyromyia barretti',
    r'\bPsathyromyia\s+barrettoi\b': 'Psathyromyia barrettoi',
    r'\bPsathyromyia\s+brasiliensis\b': 'Psathyromyia brasiliensis',
    r'\bPsathyromyia\s+campograndensis\b': 'Psathyromyia campograndensis',
    r'\bPsathyromyia\s+castilloi\b': 'Psathyromyia castilloi',
    r'\bPsathyromyia\s+coutinhoi\b': 'Psathyromyia coutinhoi',
    r'\bPsathyromyia\s+cratifer\b': 'Psathyromyia cratifer',
    r'\bPsathyromyia\s+dasymera\b': 'Psathyromyia dasymera',
    r'\bPsathyromyia\s+digitata\b': 'Psathyromyia digitata',
    r'\bPsathyromyia\s+dreisbachi\b': 'Psathyromyia dreisbachi',
    r'\bPsathyromyia\s+guatemalensis\b': 'Psathyromyia guatemalensis',
    r'\bPsathyromyia\s+hermanlenti\b': 'Psathyromyia hermanlenti',
    r'\bPsathyromyia\s+lutziana\b': 'Psathyromyia lutziana',
    r'\bPsathyromyia\s+maya\b': 'Psathyromyia maya',
    r'\bPsathyromyia\s+naftalekatzi\b': 'Psathyromyia naftalekatzi',
    r'\bPsathyromyia\s+pelloni\b': 'Psathyromyia pelloni',
    r'\bPsathyromyia\s+pifanoi\b': 'Psathyromyia pifanoi',
    r'\bPsathyromyia\s+pradobarrientosi\b': 'Psathyromyia pradobarrientosi',
    r'\bPsathyromyia\s+punctigeniculata\b': 'Psathyromyia punctigeniculata',
    r'\bPsathyromyia\s+runoides\b': 'Psathyromyia runoides',
    r'\bPsathyromyia\s+ruparupa\b': 'Psathyromyia ruparupa',
    r'\bPsathyromyia\s+scaffi\b': 'Psathyromyia scaffi',
    r'\bPsathyromyia\s+schleei\b': 'Psathyromyia schleei',
    r'\bPsathyromyia\s+shannoni\b': 'Psathyromyia shannoni',
    r'\bPsathyromyia\s+soccula\b': 'Psathyromyia soccula',
    r'\bPsathyromyia\s+undulata\b': 'Psathyromyia undulata',
    r'\bPsathyromyia\s+volcanensis\b': 'Psathyromyia volcanensis',
    r'\bPsychodopygus\s+arthuri\b': 'Psychodopygus arthuri',
    r'\bPsychodopygus\s+ayrozai\b': 'Psychodopygus ayrozai',
    r'\bPsychodopygus\s+bernalei\b': 'Psychodopygus bernalei',
    r'\bPsychodopygus\s+bispinosus\b': 'Psychodopygus bispinosus',
    r'\bPsychodopygus\s+chagasi\b': 'Psychodopygus chagasi',
    r'\bPsychodopygus\s+claustrei\b': 'Psychodopygus claustrei',
    r'\bPsychodopygus\s+complexus\b': 'Psychodopygus complexus',
    r'\bPsychodopygus\s+corossoniensis\b': 'Psychodopygus corossoniensis',
    r'\bPsychodopygus\s+davisi\b': 'Psychodopygus davisi',
    r'\bPsychodopygus\s+dorlinsis\b': 'Psychodopygus dorlinsis',
    r'\bPsychodopygus\s+douradoi\b': 'Psychodopygus douradoi',
    r'\bPsychodopygus\s+fairchildi\b': 'Psychodopygus fairchildi',
    r'\bPsychodopygus\s+fairtigi\b': 'Psychodopygus fairtigi',
    r'\bPsychodopygus\s+francoisleponti\b': 'Psychodopygus francoisleponti',
    r'\bPsychodopygus\s+geniculatus\b': 'Psychodopygus geniculatus',
    r'\bPsychodopygus\s+guyanensis\b': 'Psychodopygus guyanensis',
    r'\bPsychodopygus\s+hirsutus\b': 'Psychodopygus hirsutus',
    r'\bPsychodopygus\s+joliveti\b': 'Psychodopygus joliveti',
    r'\bPsychodopygus\s+killicki\b': 'Psychodopygus killicki',
    r'\bPsychodopygus\s+lainsoni\b': 'Psychodopygus lainsoni',
    r'\bPsychodopygus\s+leonidasdeanei\b': 'Psychodopygus leonidasdeanei',
    r'\bPsychodopygus\s+llanosmartinsi\b': 'Psychodopygus llanosmartinsi',
    r'\bPsychodopygus\s+lloydi\b': 'Psychodopygus lloydi',
    r'\bPsychodopygus\s+luisleoni\b': 'Psychodopygus luisleoni',
    r'\bPsychodopygus\s+matosi\b': 'Psychodopygus matosi',
    r'\bPsychodopygus\s+nocticolus\b': 'Psychodopygus nocticolus',
    r'\bPsychodopygus\s+panamensis\b': 'Psychodopygus panamensis',
    r'\bPsychodopygus\s+parimaensis\b': 'Psychodopygus parimaensis',
    r'\bPsychodopygus\s+recurvus\b': 'Psychodopygus recurvus',
    r'\bPsychodopygus\s+squamiventris\b': 'Psychodopygus squamiventris',
    r'\bPsychodopygus\s+wellcomei\b': 'Psychodopygus wellcomei',
    r'\bPsychodopygus\s+yasuniensis\b': 'Psychodopygus yasuniensis',
    r'\bPsychodopygus\s+yucumensis\b': 'Psychodopygus yucumensis',
    r'\bPsychododpygus\s+paraensis\b': 'Psychododpygus paraensis',
    r'\bSciopemyia\s+fluviatilis\b': 'Sciopemyia fluviatilis',
    r'\bSciopemyia\s+microps\b': 'Sciopemyia microps',
    r'\bSciopemyia\s+nematoducta\b': 'Sciopemyia nematoducta',
    r'\bSciopemyia\s+pennyi\b': 'Sciopemyia pennyi',
    r'\bSciopemyia\s+preclara\b': 'Sciopemyia preclara',
    r'\bSciopemyia\s+servulolimai\b': 'Sciopemyia servulolimai',
    r'\bSciopemyia\s+sordellii\b': 'Sciopemyia sordellii',
    r'\bSciopemyia\s+vattierae\b': 'Sciopemyia vattierae',
    r'\bTrichophoromyia\s+acostai\b': 'Trichophoromyia acostai',
    r'\bTrichophoromyia\s+adelsonsouzai\b': 'Trichophoromyia adelsonsouzai',
    r'\bTrichophoromyia\s+arevaloi\b': 'Trichophoromyia arevaloi',
    r'\bTrichophoromyia\s+auraensis\b': 'Trichophoromyia auraensis',
    r'\bTrichophoromyia\s+beniensis\b': 'Trichophoromyia beniensis',
    r'\bTrichophoromyia\s+bettinii\b': 'Trichophoromyia bettinii',
    r'\bTrichophoromyia\s+brachipyga\b': 'Trichophoromyia brachipyga',
    r'\bTrichophoromyia\s+castanheirai\b': 'Trichophoromyia castanheirai',
    r'\bTrichophoromyia\s+cellulana\b': 'Trichophoromyia cellulana',
    r'\bTrichophoromyia\s+clitella\b': 'Trichophoromyia clitella',
    r'\bTrichophoromyia\s+dunhami\b': 'Trichophoromyia dunhami',
    r'\bTrichophoromyia\s+eurypyga\b': 'Trichophoromyia eurypyga',
    r'\bTrichophoromyia\s+flochi\b': 'Trichophoromyia flochi',
    r'\bTrichophoromyia\s+gibba\b': 'Trichophoromyia gibba',
    r'\bTrichophoromyia\s+howardi\b': 'Trichophoromyia howardi',
    r'\bTrichophoromyia\s+incasica\b': 'Trichophoromyia incasica',
    r'\bTrichophoromyia\s+ininii\b': 'Trichophoromyia ininii',
    r'\bTrichophoromyia\s+lopesi\b': 'Trichophoromyia lopesi',
    r'\bTrichophoromyia\s+loretonensis\b': 'Trichophoromyia loretonensis',
    r'\bTrichophoromyia\s+meirai\b': 'Trichophoromyia meirai',
    r'\bTrichophoromyia\s+melloi\b': 'Trichophoromyia melloi',
    r'\bTrichophoromyia\s+napoensis\b': 'Trichophoromyia napoensis',
    r'\bTrichophoromyia\s+natauensis\b': 'Trichophoromyia natauensis',
    r'\bTrichophoromyia\s+nemorosa\b': 'Trichophoromyia nemorosa',
    r'\bTrichophoromyia\s+omagua\b': 'Trichophoromyia omagua',
    r'\bTrichophoromyia\s+pabloi\b': 'Trichophoromyia pabloi',
    r'\bTrichophoromyia\s+pastazaensis\b': 'Trichophoromyia pastazaensis',
    r'\bTrichophoromyia\s+readyi\b': 'Trichophoromyia readyi',
    r'\bTrichophoromyia\s+reburra\b': 'Trichophoromyia reburra',
    r'\bTrichophoromyia\s+reinerti\b': 'Trichophoromyia reinerti',
    r'\bTrichophoromyia\s+ruii\b': 'Trichophoromyia ruii',
    r'\bTrichophoromyia\s+ruifreitasi\b': 'Trichophoromyia ruifreitasi',
    r'\bTrichophoromyia\s+saltuosa\b': 'Trichophoromyia saltuosa',
    r'\bTrichophoromyia\s+sinuosa\b': 'Trichophoromyia sinuosa',
    r'\bTrichophoromyia\s+ubiquitalis\b': 'Trichophoromyia ubiquitalis',
    r'\bTrichophoromyia\s+uniniensis\b': 'Trichophoromyia uniniensis',
    r'\bTrichophoromyia\s+velascoi\b': 'Trichophoromyia velascoi',
    r'\bTrichophoromyia\s+viannamartinsi\b': 'Trichophoromyia viannamartinsi',
    r'\bTrichophoromyia\s+wilkersoni\b': 'Trichophoromyia wilkersoni',
    r'\bTrichopygomyia\s+conviti\b': 'Trichopygomyia conviti',
    r'\bTrichopygomyia\s+dasypodogeton\b': 'Trichopygomyia dasypodogeton',
    r'\bTrichopygomyia\s+depaquiti\b': 'Trichopygomyia depaquiti',
    r'\bTrichopygomyia\s+elegans\b': 'Trichopygomyia elegans',
    r'\bTrichopygomyia\s+ferroae\b': 'Trichopygomyia ferroae',
    r'\bTrichopygomyia\s+gantieri\b': 'Trichopygomyia gantieri',
    r'\bTrichopygomyia\s+longispina\b': 'Trichopygomyia longispina',
    r'\bTrichopygomyia\s+martinezi\b': 'Trichopygomyia martinezi',
    r'\bTrichopygomyia\s+pinna\b': 'Trichopygomyia pinna',
    r'\bTrichopygomyia\s+ratcliffei\b': 'Trichopygomyia ratcliffei',
    r'\bTrichopygomyia\s+rondoniensis\b': 'Trichopygomyia rondoniensis',
    r'\bTrichopygomyia\s+trichopyga\b': 'Trichopygomyia trichopyga',
    r'\bTrichopygomyia\s+triramula\b': 'Trichopygomyia triramula',
    r'\bTrichopygomyia\s+turelli\b': 'Trichopygomyia turelli',
    r'\bTrichopygomyia\s+wagleyi\b': 'Trichopygomyia wagleyi',
    r'\bTrichopygomyia\s+witoto\b': 'Trichopygomyia witoto',
    r'\bViannamyia\s+caprina\b': 'Viannamyia caprina',
    r'\bViannamyia\s+fariasi\b': 'Viannamyia fariasi',
    r'\bViannamyia\s+tuberculata\b': 'Viannamyia tuberculata',
    r'\bVinnamyia\s+furcata\b': 'Vinnamyia furcata',
    r'\bWarileya\s+euniceae\b': 'Warileya euniceae',
    r'\bWarileya\s+fourgassiensis\b': 'Warileya fourgassiensis',
    r'\bWarileya\s+leponti\b': 'Warileya leponti',
    r'\bWarileya\s+lumbrerasi\b': 'Warileya lumbrerasi',
    r'\bWarileya\s+nigrosaccula\b': 'Warileya nigrosaccula',
    r'\bWarileya\s+phlebotomanica\b': 'Warileya phlebotomanica',
    r'\bWarileya\s+rotundipennis\b': 'Warileya rotundipennis',
    r'\bWarileya\s+yungasi\b': 'Warileya yungasi',
}

# ------------------------------------------------------------
# Geração automática de padrões adicionais (nomes correntes e abreviaturas)
# ------------------------------------------------------------
nomes_correntes_unicos = set(MAPEAMENTO_ESPECIES.values())
mapeamento_adicional = {}

for nome_corrente in nomes_correntes_unicos:
    padrao_regex = r'\b' + re.escape(nome_corrente).replace(r'\ ', r'\s+') + r'\b'
    if padrao_regex not in MAPEAMENTO_ESPECIES:
        mapeamento_adicional[padrao_regex] = nome_corrente

# abreviaturas do tipo "G. species"
for nome_corrente in nomes_correntes_unicos:
    partes = nome_corrente.split()
    if len(partes) >= 2:
        genero = partes[0]
        especie = partes[1]
        padrao_abreviado = r'\b' + re.escape(genero[0]) + r'\.\s+' + re.escape(especie) + r'\b'
        if padrao_abreviado not in MAPEAMENTO_ESPECIES:
            mapeamento_adicional[padrao_abreviado] = nome_corrente

MAPEAMENTO_ESPECIES.update(mapeamento_adicional)

# Compila padrões (case-insensitive)
MAPEAMENTO_COMPILADO = {
    re.compile(padrao, re.IGNORECASE): substituicao
    for padrao, substituicao in MAPEAMENTO_ESPECIES.items()
}

# ------------------------------------------------------------
# Função de normalização de nomes (aplica sinonímias)
# ------------------------------------------------------------
def normalizar_nomes_flebotomineos(texto, use_underscores=False, debug=False):
    """
    Substitui ocorrências (padrões em MAPEAMENTO_COMPILADO) pelo nome corrente.
    If use_underscores=True, replaces spaces by underscores in the replacement (good for tokenization).
    """
    if not texto:
        return texto
    for padrao_compilado, substituicao_original in MAPEAMENTO_COMPILADO.items():
        substituicao = substituicao_original.replace(' ', '_') if use_underscores else substituicao_original
        novo_texto, n = padrao_compilado.subn(substituicao, texto)
        if debug and n > 0:
            print(f"[DEBUG] Substituído: '{padrao_compilado.pattern}' → '{substituicao}' ({n} vezes)")
        texto = novo_texto
    return texto

# ------------------------------------------------------------
# Extração de artigos do arquivo PubMed (format .txt MEDLINE-like)
# ------------------------------------------------------------
def extrair_artigos(texto, use_underscores=False, debug=False):
    artigos_raw = re.split(r'\n(?=PMID-)', texto)
    artigos = []
    for artigo_raw in artigos_raw:
        if not artigo_raw.strip():
            continue
        linhas = artigo_raw.strip().split('\n')
        bloco_ti = []
        bloco_ab = []
        buffer = ''
        tipo_campo = None
        for linha in linhas:
            match_ti = re.match(r'^(TI)\s+-\s(.*)', linha)
            match_ab = re.match(r'^(AB)\s+-\s(.*)', linha)
            if match_ti or match_ab:
                if tipo_campo == 'TI':
                    bloco_ti.append(buffer)
                elif tipo_campo == 'AB':
                    bloco_ab.append(buffer)
                match = match_ti or match_ab
                tipo_campo = match.group(1)
                buffer = match.group(2).strip()
            elif re.match(r'^\s{6}', linha) and tipo_campo:
                buffer += ' ' + linha.strip()
            else:
                if tipo_campo == 'TI':
                    bloco_ti.append(buffer)
                elif tipo_campo == 'AB':
                    bloco_ab.append(buffer)
                buffer = ''
                tipo_campo = None
        if tipo_campo == 'TI':
            bloco_ti.append(buffer)
        elif tipo_campo == 'AB':
            bloco_ab.append(buffer)

        # Normaliza nomes (aplicando sinonímias). A opção use_underscores controla se
        # nomes compósitos viram com underscore (útil para tokenização posterior).
        ti_texto = normalizar_nomes_flebotomineos(' '.join(bloco_ti), use_underscores=use_underscores, debug=debug)
        ab_texto = normalizar_nomes_flebotomineos(' '.join(bloco_ab), use_underscores=use_underscores, debug=debug)
        artigos.append((ti_texto, ab_texto))
    return artigos

# ------------------------------------------------------------
# Tokenização / filtragem
# ------------------------------------------------------------
def tokenizar_e_filtrar(texto):
    tokens = word_tokenize(texto.lower(), language='english')
    return [p for p in tokens if (p.isalpha() or '_' in p) and p not in stop_words and len(p) > 1]

# ------------------------------------------------------------
# Contagem por artigo (títulos + abstracts)
# ------------------------------------------------------------
def contar_por_artigo(artigos):
    cont_ti = Counter()
    cont_ab = Counter()
    cont_tiab = Counter()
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

# ------------------------------------------------------------
# MAIN: gera planilha de frequência (palavras normalizadas com underscores)
# ------------------------------------------------------------
def main(entrada, saida, debug=False):
    texto = Path(entrada).read_text(encoding='utf-8')
    # use_underscores=True para que nomes compostos fiquem como token único (ex: Genus_species)
    artigos = extrair_artigos(texto, use_underscores=True, debug=debug)
    cont_tiab, cont_ti, cont_ab, artigos_por_palavra = contar_por_artigo(artigos)
    dados = []
    for palavra, freq_tiab in cont_tiab.most_common():
        freq_ti = cont_ti.get(palavra, 0)
        freq_ab = cont_ab.get(palavra, 0)
        artigos_com_palavra = len(artigos_por_palavra.get(palavra, set()))
        dados.append([palavra, freq_tiab, freq_ti, freq_ab, artigos_com_palavra])
    df = pd.DataFrame(dados, columns=['palavra', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'art'])
    df.to_excel(saida, index=False)
    print(f"Arquivo Excel com frequência de palavras gerado: {saida}")

# ------------------------------------------------------------
# Conta frases/termos específicos (frases são tratadas por substring)
# ------------------------------------------------------------
def contar_frases_especificas(artigos, frases):
    contagens = []
    frases_lower = [f.lower() for f in frases]
    for frase in frases_lower:
        freq_ti, freq_ab, freq_tiab, artigos_com_termo = 0, 0, 0, 0
        for ti, ab in artigos:
            ti_l = ti.lower()
            ab_l = ab.lower()
            n_ti = ti_l.count(frase)
            n_ab = ab_l.count(frase)
            if n_ti > 0 or n_ab > 0:
                artigos_com_termo += 1
            freq_ti += n_ti
            freq_ab += n_ab
            freq_tiab += n_ti + n_ab
        contagens.append([frase, freq_tiab, freq_ti, freq_ab, artigos_com_termo])
    return contagens

def main_frases(entrada, saida, frases, debug=False):
    texto = Path(entrada).read_text(encoding='utf-8')
    # Para busca por frases usamos use_underscores=False (frases são substring no texto 'normalizado com espaços')
    artigos = extrair_artigos(texto, use_underscores=False, debug=debug)

    # --- Mapeia termos fornecidos pelo usuário para nomes correntes usando o mesmo mapeamento ---
    frases_map = []
    for f in frases:
        f = f.strip()
        if not f:
            continue
        # aplica normalização (sinonímia). Mantemos use_underscores=False para preservar espaços em frases.
        mapped = normalizar_nomes_flebotomineos(f, use_underscores=False, debug=debug)
        # se o usuário procurou pelo formato com underline (ex.: Genus_species), também
        # adicionamos a versão with underscore para cobrir ambos os casos no texto.
        mapped_underscore = mapped.replace(' ', '_')
        # adicionamos ambas (sem duplicar)
        if mapped.lower() not in [x.lower() for x in frases_map]:
            frases_map.append(mapped)
        if mapped_underscore.lower() not in [x.lower() for x in frases_map]:
            frases_map.append(mapped_underscore)

    if debug:
        print("[DEBUG] Frases originais:", frases)
        print("[DEBUG] Frases mapeadas para busca:", frases_map)

    resultados = contar_frases_especificas(artigos, frases_map)
    df = pd.DataFrame(resultados, columns=[
        'termo', 'frequencia_tiab', 'frequencia_ti', 'frequencia_ab', 'artigos_com_termo'
    ])
    df.to_excel(saida, index=False)
    print(f"Busca por frases/termos finalizada e salva em: {saida}")

# ------------------------------------------------------------
# CLI (argparse) — agora o --ws funciona de forma independente
# ------------------------------------------------------------
def build_arg_parser():
    p = argparse.ArgumentParser(
        description="piperev11.py — analisa arquivo PubMed (.txt MEDLINE-like) e gera planilhas de frequência.\n"
                    "Use --ws / --wordsearch para procurar termos/frases específicos (agora funciona sem depender de outras flags)."
    )
    p.add_argument("entrada", help="Arquivo de entrada (arquivo .txt exportado do PubMed / MEDLINE-like).")
    p.add_argument("saida", help="Arquivo Excel de saída (ex.: out.xlsx).")
    p.add_argument("--ws", "--wordsearch", nargs='+', dest='wordsearch',
                   help='Procura por uma ou mais frases/termos. Ex: --ws "Lutzomyia flaviscutellata" "sand fly"')
    p.add_argument("--both", action='store_true',
                   help="Se passado junto com --ws executa também a contagem geral (main) antes do wordsearch.")
    p.add_argument("--debug", action='store_true', help="Modo debug — imprime substituições / mapeamentos encontrados.")
    return p

# ------------------------------------------------------------
# Entry point
# ------------------------------------------------------------
if __name__ == '__main__':
    parser = build_arg_parser()
    args = parser.parse_args()

    entrada = args.entrada
    saida = args.saida
    debug = args.debug

    # valida entrada
    if not Path(entrada).exists():
        print(f"ERRO: O arquivo de entrada '{entrada}' não foi encontrado.")
        sys.exit(1)

    try:
        # Se --ws foi fornecido
        if args.wordsearch:
            # Se user pediu ambos, roda main (frequência) antes
            if args.both:
                freq_out = Path(saida).with_name(Path(saida).stem + "_freq.xlsx")
                main(entrada, str(freq_out), debug=debug)

            # roda somente a busca por termos (independente de outros flags)
            main_frases(entrada, saida, frases=args.wordsearch, debug=debug)

        else:
            # Sem --ws: comportamento padrão -> gera tabela de frequência
            main(entrada, saida, debug=debug)

    except FileNotFoundError:
        print(f"ERRO: O arquivo de entrada '{entrada}' não foi encontrado.")
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")
        if debug:
            import traceback
            traceback.print_exc()
