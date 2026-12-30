/**
 * Install guide shown on the website (/docs). Same content as docs/install.md in the repo,
 * kept here as data so it is bilingual. Inline marks: **bold**, `code`, [text](url).
 */
import { REPO_URL } from '../lib/site'

export type Block =
  | { p: string }
  | { list: string[] }
  | { code: string; lang?: string }
  | { note: string; tone?: 'info' | 'warn' }
  | { table: string[][] }

export interface Section {
  id: string
  title: string
  blocks: Block[]
}

const CLONE = `git clone ${REPO_URL}.git nitomatch
cd nitomatch`

export const DOCS: Record<'fr' | 'en', Section[]> = {
  fr: [
    {
      id: 'choose',
      title: 'Quelle installation choisir ?',
      blocks: [
        {
          p: "NitoMatch est une application web qui tourne **sur ton PC** : un serveur Python fait l'analyse (sur la carte graphique si possible) et l'interface s'ouvre dans ton navigateur. Deux façons de l'installer :",
        },
        {
          table: [
            ['', 'Installation directe', 'Docker'],
            ['Pour qui', 'Windows (recommandé), Linux, macOS', 'Linux avec GPU NVIDIA ou AMD, serveur, NAS'],
            [
              'Ce qu’il faut',
              'Python 3.12, Node 20+, ffmpeg, Git',
              'Docker (+ NVIDIA Container Toolkit pour NVIDIA, pilote AMD pour AMD)',
            ],
            ['Espace disque', '≈ 5 Go', '≈ 8 Go (image NVIDIA), davantage pour l’image AMD'],
            ['Avantages', 'Le plus rapide, accès direct à tes vidéos', 'Une commande, rien à installer sur la machine'],
          ],
        },
        {
          note: "Sous Windows, l'installation directe est la plus simple : Docker Desktop passe par WSL2, l'image est lourde et la lecture de grosses vidéos est plus lente. Sous Linux avec une carte NVIDIA ou AMD, Docker est très confortable.",
        },
      ],
    },
    {
      id: 'requirements',
      title: 'Configuration minimale',
      blocks: [
        { p: 'Ce qu’il faut pour faire tourner NitoMatch, et ce qui rend l’analyse confortable :' },
        {
          table: [
            ['', 'Minimum', 'Recommandé'],
            ['Système', 'Windows, Linux ou macOS, en 64 bits', 'Windows 11 ou Linux'],
            ['Processeur', '64 bits : Intel, AMD ou puce Apple', '8 cœurs, surtout sans carte graphique'],
            ['Mémoire vive', '8 Go', '16 Go, surtout sans carte graphique'],
            [
              'Carte graphique',
              'Aucune : l’analyse tourne alors sur le processeur, environ dix fois plus lentement',
              'NVIDIA, AMD, Intel Arc ou puce Apple, avec 6 Go de mémoire ou plus (voir « Cartes graphiques »)',
            ],
            [
              'Espace disque',
              '5 Go pour l’installation directe (8 Go avec Docker), plus la place de tes vidéos',
              '20 Go libres',
            ],
            [
              'Logiciels',
              'Python 3.11, Node.js 20.19, ffmpeg et Git (ou Docker seul)',
              'Python 3.12, Node.js LTS actuel',
            ],
            ['Navigateur', 'Chrome, Edge, Firefox ou Safari à jour', '–'],
            ['Internet', 'Pour l’installation et le premier lancement (téléchargement des modèles)', '–'],
          ],
        },
        {
          p: '**Mesuré** sur un portable (Ryzen 7 à 8 cœurs, 16 Go de mémoire vive, RTX 4060 de 8 Go) avec un match de simple en 1080p à 60 images par seconde :',
        },
        {
          list: [
            'Avec la carte graphique : environ 4 minutes de calcul par minute de vidéo, moins de 3 Go de mémoire vive et jusqu’à 7 Go sur la carte.',
            'Sans carte graphique : environ 45 minutes de calcul par minute de vidéo et jusqu’à 6 Go de mémoire vive.',
            'Une vidéo à 30 images par seconde demande environ deux fois moins de temps.',
          ],
        },
        {
          note: 'Avec une carte de moins de 8 Go, l’analyse réduit d’elle-même la taille de ses lots : elle a abouti à la même vitesse avec la carte limitée à 4 Go. En dessous de 4 Go, ce n’est pas testé.',
        },
      ],
    },
    {
      id: 'windows',
      title: 'Windows',
      blocks: [
        {
          p: '1. Installe les prérequis (une seule fois), par exemple avec winget dans PowerShell. Une seule commande installe les quatre (Python, Node, ffmpeg, Git) et accepte leurs licences, sans s’arrêter pour poser la question :',
        },
        {
          code: 'winget install Python.Python.3.12 OpenJS.NodeJS.LTS Gyan.FFmpeg Git.Git --accept-package-agreements --accept-source-agreements',
          lang: 'powershell',
        },
        {
          p: '2. Ferme PowerShell et rouvre-le **normalement** (pas « en tant qu’administrateur » : il s’ouvrirait dans `C:\\WINDOWS\\System32`), puis récupère le projet dans ton dossier personnel et lance l’installation (environnement Python avec la version de PyTorch de ta carte graphique, interface, poids du suivi du volant) :',
        },
        { code: `cd $HOME\n${CLONE}\n.\\setup.ps1`, lang: 'powershell' },
        {
          p: '3. Démarre NitoMatch. Deux fenêtres s’ouvrent (le serveur et l’interface), puis l’application s’ouvre dans ton navigateur sur http://localhost:5173 dès que le serveur est prêt, au bout de quelques secondes :',
        },
        { code: '.\\start.ps1', lang: 'powershell' },
        {
          note: 'Si PowerShell refuse de lancer les scripts : `powershell -ExecutionPolicy Bypass -File .\\setup.ps1` (idem pour start.ps1).',
          tone: 'warn',
        },
      ],
    },
    {
      id: 'linux',
      title: 'Linux et macOS',
      blocks: [
        {
          p: 'Prérequis : Python 3.12 (avec venv), Node 20 ou plus récent (via [nvm](https://github.com/nvm-sh/nvm) si ta distribution est en retard), ffmpeg et Git. Exemple sous Ubuntu / Debian :',
        },
        { code: 'sudo apt install python3.12 python3.12-venv ffmpeg git', lang: 'bash' },
        { p: 'Puis :' },
        { code: `${CLONE}\n./setup.sh\n./start.sh`, lang: 'bash' },
        {
          p: '`setup.sh` regarde ta carte graphique et installe la version de PyTorch qui lui correspond : NVIDIA, AMD, Intel Arc ou puce Apple, sinon la version processeur.',
        },
      ],
    },
    {
      id: 'gpu',
      title: 'Cartes graphiques',
      blocks: [
        {
          p: 'L’analyse tourne sur la carte graphique que PyTorch sait utiliser. L’installation la choisit toute seule :',
        },
        {
          table: [
            ['Carte', 'Windows', 'Linux', 'macOS'],
            ['NVIDIA', 'automatique', 'automatique', '–'],
            ['AMD Radeon', 'version d’AMD à installer à la main (cartes récentes)', 'automatique (ROCm)', '–'],
            ['Intel Arc, Core Ultra', 'automatique', 'automatique', '–'],
            ['Apple (M1 et suivants)', '–', '–', 'automatique'],
            ['Aucune', 'processeur', 'processeur', 'processeur'],
          ],
        },
        {
          p: 'Sous **Windows avec une carte AMD**, l’installation met la version processeur, qui fonctionne tout de suite. Pour utiliser la carte, installe le PyTorch publié par AMD dans `backend\\.venv` en suivant [son guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) (cartes récentes seulement), puis relance `.\\setup.ps1 -Torch skip`.',
        },
        {
          p: 'Sous **Linux avec une carte AMD**, ROCm ouvre la carte par `/dev/kfd` et `/dev/dri`, qui appartiennent aux groupes `render` et `video` : ajoute ton utilisateur à ces groupes (`sudo usermod -aG render,video $USER`), puis ferme ta session et rouvre-la. L’image Docker tourne en root et n’en a pas besoin.',
        },
        {
          p: 'Pour choisir toi-même : `.\\setup.ps1 -Torch cpu` ou `./setup.sh --torch=cpu` (valeurs : `cuda`, `rocm`, `xpu`, `mps`, `cpu`, `skip`). Une fois installé, la variable `NITOMATCH_DEVICE` force le processeur ou une carte précise (`cpu`, `cuda:1`…).',
        },
        {
          p: 'La vidéo finale est encodée par la carte graphique quand son encodeur fonctionne (NVIDIA, AMD, Intel, Apple), sinon par le processeur.',
        },
        {
          note: 'À ce jour, seules les cartes NVIDIA sont testées par les mainteneurs. Les autres passent par le même code et sont prises en charge par PyTorch : si quelque chose cloche avec la tienne, ouvre une issue.',
        },
      ],
    },
    {
      id: 'cli',
      title: 'En ligne de commande',
      blocks: [
        {
          p: 'Pour analyser une vidéo sans ouvrir l’interface : le script pose les questions (simple ou double, noms, langue) et ouvre une fenêtre pour cliquer les 4 coins du terrain.',
        },
        {
          code: '.\\analyse.ps1 C:\\videos\\match.mp4      # Windows\n./analyse.sh ~/videos/match.mp4        # Linux, macOS',
          lang: 'bash',
        },
        {
          p: 'Il écrit, à côté de la vidéo, un dossier avec `output.mp4` (la vidéo avec le HUD), `stats.json` (joueurs, échanges, coups, score, conseils) et `court_check.jpg` (le terrain tel qu’il a été compris).',
        },
        {
          list: [
            '`--yes` ne pose aucune question : donne alors au moins `--corners "x,y;x,y;x,y;x,y"` (les deux coins d’une ligne de fond, puis les deux de l’autre).',
            '`--start` et `--end` (en secondes) n’analysent qu’une partie de la vidéo.',
            '`--final-score 21-15` rend les points plus fiables quand tu connais le score.',
            '`--library` ajoute l’analyse à la liste de l’interface, où tu peux corriger les échanges et voir le replay 3D.',
            '`--help` liste toutes les options.',
          ],
        },
        {
          note: 'L’interface reste l’outil complet (réglage du HUD, corrections, replay 3D) : la ligne de commande est le chemin rapide, avec le HUD par défaut.',
        },
      ],
    },
    {
      id: 'storage',
      title: 'Choisir où vont les vidéos et les analyses',
      blocks: [
        {
          p: 'Les vidéos envoyées à NitoMatch et leurs analyses vont dans le dossier `data` du projet. Pour les garder ailleurs, par exemple sur un disque qui a plus de place :',
        },
        {
          list: [
            '**Dans l’appli** : l’icône de disque en haut à droite (**Stockage**) montre le dossier utilisé et la place libre. Donne le chemin complet d’un autre dossier, puis redémarre NitoMatch.',
            '**À l’installation** : `.\\setup.ps1 -DataDir E:\\NitoMatch` ou `./setup.sh --data-dir=/mnt/videos/nitomatch`.',
            '**Avec Docker** : écris `NITOMATCH_DATA_DIR=/mnt/videos/nitomatch` dans un fichier `.env` à côté de `docker-compose.yml`, puis relance la commande.',
          ],
        },
        {
          p: 'Compte environ 15 Go pour 10 Go de vidéo en badminton ou en tennis (2.7K, 60 images par seconde), et jusqu’à 25 Go si tu n’en analyses qu’une longue partie. NitoMatch vérifie la place avant l’envoi et avant l’analyse.',
        },
        {
          note: 'Rien n’est déplacé : les analyses déjà faites restent dans l’ancien dossier, et reviennent si tu le choisis à nouveau. La page Stockage explique comment les emporter.',
        },
      ],
    },
    {
      id: 'docker',
      title: 'Docker',
      blocks: [
        {
          p: 'Avec une carte NVIDIA : sous Linux, installe le [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) ; sous Windows, Docker Desktop (moteur WSL2) gère le GPU tout seul.',
        },
        {
          p: 'Avec une carte AMD (sous Linux) : installe le pilote AMD (`amdgpu`) sur la machine. Docker passe la carte au conteneur comme un périphérique, aucun toolkit n’est nécessaire.',
        },
        {
          code: `${CLONE}\ndocker compose --profile nvidia up -d --build   # GPU NVIDIA\ndocker compose --profile rocm   up -d --build   # GPU AMD\ndocker compose --profile cpu    up -d --build   # processeur seul`,
          lang: 'bash',
        },
        {
          p: 'Ouvre ensuite http://localhost:8000 : le serveur sert aussi l’interface. Les analyses sont gardées dans `./data`, les modèles dans un volume Docker (téléchargés au premier démarrage).',
        },
      ],
    },
    {
      id: 'first',
      title: 'Première analyse',
      blocks: [
        {
          list: [
            '**Importer** la vidéo (MP4, MOV, MKV, WEBM) depuis la page Badminton.',
            '**Extrait** (facultatif) : ne garder que le match, sans l’échauffement.',
            '**Terrain** : cliquer les 4 coins du terrain (un coin hors de l’image se place dans la marge autour, puis s’ajuste au pixel près), puis **Ajuster aux lignes** ; vérifier que le filet bleu en pointillé suit la bande du filet.',
            '**Joueurs** : simple ou double, détecter les joueurs, leur donner un nom.',
            '**HUD** : partir d’un modèle, régler couleurs, éléments et logo du club.',
            '**Analyse** : score de départ et, si tu le connais, score final ou déroulé complet, puis **Générer**.',
            '**Résultats** : vidéo HUD, statistiques, échanges (corrige un vainqueur mal détecté, tout est recalculé sans relancer la détection), conseils par niveau (débutant, intermédiaire, confirmé) avec un plan de jeu par équipe, et **replay 3D** de n’importe quel point (caméra libre, image par image, captures, schémas dessinés sur l’image, export vidéo). Dans le lecteur vidéo, les touches **J** et **K** reculent et avancent de 10 secondes.',
          ],
        },
        {
          p: 'Les analyses passent l’une après l’autre. Une analyse trop longue, ou lancée avec les mauvais réglages, s’arrête avec **Annuler l’analyse** (sur sa page ou dans la liste) : la suivante démarre, et les étapes déjà terminées sont conservées pour la relancer plus vite.',
        },
        { p: 'Pour t’entraîner sans vidéo, essaie la [démo](/demo).' },
      ],
    },
    {
      id: 'football',
      title: 'Football : premier match',
      blocks: [
        {
          list: [
            '**Nouveau match**, depuis la page Football : les vidéos (une par caméra, sur ce PC ou envoyées du téléphone), les deux équipes et la couleur de leurs maillots ou chasubles ; les prénoms, le score final et la taille du terrain si tu les connais.',
            '**Calibrer** chaque caméra, une fois par position : relier quelques repères du terrain entre le plan et l’image.',
            '**Lancer l’analyse** : environ une heure pour 50 minutes de jeu avec une carte graphique. Tu peux fermer la page ; une analyse arrêtée reprend là où elle en était.',
            '**Nommer les joueurs** sur leurs vignettes ou sur la vidéo, et répondre à quelques questions si tu veux.',
            '**Résultats**, **Vidéo** (la vue de dessus dessinée en direct, les actions à rejoindre d’un clic) et **Exporter** (un rapport, les données, ou le match en un fichier pour un autre ordinateur).',
          ],
        },
        {
          p: 'Une caméra fixe en hauteur qui voit tout le terrain suffit ; deux, c’est mieux. Les vidéos des caméras d’un complexe de foot à 5 marchent aussi : le chrono et le score affichés sont lus.',
        },
        {
          p: 'Des vidéos sur un autre disque ? Donne leur dossier dans la variable `NITOMATCH_VIDEOS` avant de lancer NitoMatch : elles sont proposées sans être copiées.',
        },
        {
          p: 'Préparer sur un PC, analyser sur un autre : l’onglet **Exporter** d’un match donne un fichier (sans les vidéos) que **Importer un match** reprend sur l’autre ordinateur.',
        },
      ],
    },
    {
      id: 'filming',
      title: 'Bien filmer',
      blocks: [
        {
          list: [
            'Caméra **fixe**, sur un pied, **en hauteur** (gradins, mezzanine) : tout le terrain dans l’image.',
            'Filme en **1080p** : la 4K n’améliore presque pas l’analyse mais multiplie les temps de calcul.',
            'Objectif principal (×1) plutôt que l’ultra grand-angle, qui déforme les lignes.',
            'Le volant doit rester visible au sol en fin d’échange : c’est ce qui dit in ou out.',
          ],
        },
      ],
    },
    {
      id: 'trouble',
      title: 'Dépannage',
      blocks: [
        {
          table: [
            ['Problème', 'Solution'],
            [
              '« git » n’est pas reconnu',
              'Fermer et rouvrir PowerShell après l’étape 1 de l’installation Windows pour que le PATH soit à jour, ou relancer `winget install Git.Git` puis rouvrir PowerShell.',
            ],
            [
              'Le badge indique CPU',
              'PyTorch ne voit pas ta carte graphique : mets son pilote à jour, puis relance `setup` (voir « Cartes graphiques »).',
            ],
            ['« ffmpeg introuvable »', 'Installer ffmpeg et rouvrir le terminal pour que le PATH soit à jour.'],
            [
              'Pas de suivi du volant',
              'Les poids TrackNetV3 n’ont pas été téléchargés : `python scripts/download_models.py` (depuis l’environnement du backend).',
            ],
            [
              'Port 8000 ou 5173 occupé',
              'Fermer l’autre application ou changer le port dans `start.ps1` / `start.sh`.',
            ],
            [
              '« Serveur hors ligne » en haut de la page, ou une vidéo qui ne s’envoie pas',
              'Le serveur d’analyse ne répond pas. Il met quelques secondes à démarrer, et la page le détecte toute seule dès qu’il est prêt. S’il reste hors ligne, regarde la fenêtre du serveur (celle avec « uvicorn ») : elle affiche l’erreur. Relance `setup` si l’installation a été interrompue.',
            ],
            [
              'Encodage vidéo lent',
              'L’encodeur de la carte graphique demande un pilote récent ; sinon le processeur (libx264) est utilisé automatiquement.',
            ],
          ],
        },
        { p: 'Toujours bloqué ? Ouvre une [issue sur GitHub](' + REPO_URL + '/issues) avec le message d’erreur.' },
      ],
    },
    {
      id: 'contribute',
      title: 'Contribuer',
      blocks: [
        {
          p:
            'NitoMatch est open source (licence AGPL-3.0). Les contributions passent par des pull requests relues : voir [CONTRIBUTING.md](' +
            REPO_URL +
            '/blob/main/CONTRIBUTING.md). Pour ajouter un sport, commence par [l’architecture multi-sport](' +
            REPO_URL +
            '/blob/main/docs/architecture.md).',
        },
      ],
    },
  ],
  en: [
    {
      id: 'choose',
      title: 'Which install?',
      blocks: [
        {
          p: 'NitoMatch is a web app that runs **on your PC**: a Python server does the analysis (on the graphics card when possible) and the interface opens in your browser. Two ways to install it:',
        },
        {
          table: [
            ['', 'Direct install', 'Docker'],
            ['For', 'Windows (recommended), Linux, macOS', 'Linux with an NVIDIA or AMD GPU, servers, NAS'],
            [
              'Needs',
              'Python 3.12, Node 20+, ffmpeg, Git',
              'Docker (+ NVIDIA Container Toolkit for NVIDIA, AMD driver for AMD)',
            ],
            ['Disk space', '≈ 5 GB', '≈ 8 GB (image)'],
            ['Pros', 'Fastest, direct access to your videos', 'One command, nothing installed on the host'],
          ],
        },
        {
          note: 'On Windows the direct install is simplest: Docker Desktop goes through WSL2, the image is heavy and reading large videos is slower. On Linux with an NVIDIA or AMD card, Docker is very convenient.',
        },
      ],
    },
    {
      id: 'requirements',
      title: 'Minimum requirements',
      blocks: [
        { p: 'What it takes to run NitoMatch, and what makes the analysis comfortable:' },
        {
          table: [
            ['', 'Minimum', 'Recommended'],
            ['System', 'Windows, Linux or macOS, 64-bit', 'Windows 11 or Linux'],
            ['Processor', '64-bit: Intel, AMD or Apple silicon', '8 cores, above all without a graphics card'],
            ['Memory', '8 GB', '16 GB, above all without a graphics card'],
            [
              'Graphics card',
              'None: the analysis then runs on the processor, about ten times slower',
              'NVIDIA, AMD, Intel Arc or Apple silicon, with 6 GB of memory or more (see "Graphics cards")',
            ],
            ['Disk space', '5 GB for a direct install (8 GB with Docker), plus room for your videos', '20 GB free'],
            [
              'Software',
              'Python 3.11, Node.js 20.19, ffmpeg and Git (or Docker alone)',
              'Python 3.12, the current Node.js LTS',
            ],
            ['Browser', 'An up-to-date Chrome, Edge, Firefox or Safari', '–'],
            ['Internet', 'For the install and the first run (the models are downloaded)', '–'],
          ],
        },
        {
          p: '**Measured** on a laptop (8-core Ryzen 7, 16 GB of memory, 8 GB RTX 4060) with a 1080p singles match at 60 frames per second:',
        },
        {
          list: [
            'With the graphics card: about 4 minutes of computing per minute of video, less than 3 GB of memory and up to 7 GB on the card.',
            'Without a graphics card: about 45 minutes of computing per minute of video and up to 6 GB of memory.',
            'A video at 30 frames per second takes about half that time.',
          ],
        },
        {
          note: 'With a card of less than 8 GB, the analysis lowers its batch sizes by itself: it completed at the same speed with the card limited to 4 GB. Below 4 GB it is not tested.',
        },
      ],
    },
    {
      id: 'windows',
      title: 'Windows',
      blocks: [
        {
          p: '1. Install the requirements (once), for example with winget in PowerShell. One command installs the four (Python, Node, ffmpeg, Git) and accepts their licences without stopping to ask:',
        },
        {
          code: 'winget install Python.Python.3.12 OpenJS.NodeJS.LTS Gyan.FFmpeg Git.Git --accept-package-agreements --accept-source-agreements',
          lang: 'powershell',
        },
        {
          p: '2. Close PowerShell and reopen it **the normal way** (not “as administrator”: it would start in `C:\\WINDOWS\\System32`), then get the project into your home folder and run the installer (Python environment with the PyTorch build of your graphics card, interface, shuttle tracking weights):',
        },
        { code: `cd $HOME\n${CLONE}\n.\\setup.ps1`, lang: 'powershell' },
        {
          p: '3. Start NitoMatch. Two windows open (the server and the interface), then the app opens in your browser at http://localhost:5173 once the server is ready, after a few seconds:',
        },
        { code: '.\\start.ps1', lang: 'powershell' },
        {
          note: 'If PowerShell refuses to run scripts: `powershell -ExecutionPolicy Bypass -File .\\setup.ps1` (same for start.ps1).',
          tone: 'warn',
        },
      ],
    },
    {
      id: 'linux',
      title: 'Linux and macOS',
      blocks: [
        {
          p: 'Requirements: Python 3.12 (with venv), Node 20 or newer (through [nvm](https://github.com/nvm-sh/nvm) if your distribution lags behind), ffmpeg and Git. For example on Ubuntu / Debian:',
        },
        { code: 'sudo apt install python3.12 python3.12-venv ffmpeg git', lang: 'bash' },
        { p: 'Then:' },
        { code: `${CLONE}\n./setup.sh\n./start.sh`, lang: 'bash' },
        {
          p: '`setup.sh` looks at your graphics card and installs the PyTorch build that matches it: NVIDIA, AMD, Intel Arc or Apple silicon, otherwise the CPU build.',
        },
      ],
    },
    {
      id: 'gpu',
      title: 'Graphics cards',
      blocks: [
        { p: 'The analysis runs on the graphics card PyTorch can use. The installer picks it by itself:' },
        {
          table: [
            ['Card', 'Windows', 'Linux', 'macOS'],
            ['NVIDIA', 'automatic', 'automatic', '–'],
            ['AMD Radeon', 'AMD’s own build, installed by hand (recent cards)', 'automatic (ROCm)', '–'],
            ['Intel Arc, Core Ultra', 'automatic', 'automatic', '–'],
            ['Apple (M1 and later)', '–', '–', 'automatic'],
            ['None', 'CPU', 'CPU', 'CPU'],
          ],
        },
        {
          p: 'On **Windows with an AMD card**, the installer sets up the CPU build, which works at once. To use the card, install the PyTorch that AMD publishes into `backend\\.venv` by following [its guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html) (recent cards only), then run `.\\setup.ps1 -Torch skip` again.',
        },
        {
          p: 'On **Linux with an AMD card**, ROCm opens the card through `/dev/kfd` and `/dev/dri`, which belong to the `render` and `video` groups: add your user to them (`sudo usermod -aG render,video $USER`), then log out and in again. The Docker image runs as root and does not need it.',
        },
        {
          p: 'To choose yourself: `.\\setup.ps1 -Torch cpu` or `./setup.sh --torch=cpu` (values: `cuda`, `rocm`, `xpu`, `mps`, `cpu`, `skip`). Once installed, the `NITOMATCH_DEVICE` variable forces the CPU or a given card (`cpu`, `cuda:1`…).',
        },
        {
          p: 'The final video is encoded by the graphics card when its encoder works (NVIDIA, AMD, Intel, Apple), otherwise by the CPU.',
        },
        {
          note: 'So far only NVIDIA cards are tested by the maintainers. The others go through the same code and are supported by PyTorch: if something is wrong with yours, open an issue.',
        },
      ],
    },
    {
      id: 'cli',
      title: 'Command line',
      blocks: [
        {
          p: 'To analyse a video without opening the interface: the script asks the questions (singles or doubles, names, language) and opens a window to click the 4 court corners.',
        },
        {
          code: '.\\analyse.ps1 C:\\videos\\match.mp4      # Windows\n./analyse.sh ~/videos/match.mp4        # Linux, macOS',
          lang: 'bash',
        },
        {
          p: 'It writes, next to the video, a folder with `output.mp4` (the video with the HUD), `stats.json` (players, rallies, shots, score, coaching) and `court_check.jpg` (the court as it was understood).',
        },
        {
          list: [
            '`--yes` asks nothing: then give at least `--corners "x,y;x,y;x,y;x,y"` (the two corners of one baseline, then the two of the other).',
            '`--start` and `--end` (in seconds) analyse only a part of the video.',
            '`--final-score 21-15` makes the points more reliable when you know the score.',
            '`--library` adds the analysis to the interface’s list, where you can correct rallies and watch the 3D replay.',
            '`--help` lists every option.',
          ],
        },
        {
          note: 'The interface remains the complete tool (HUD design, corrections, 3D replay): the command line is the quick way, with the default HUD.',
        },
      ],
    },
    {
      id: 'storage',
      title: 'Choose where the videos and analyses go',
      blocks: [
        {
          p: 'The videos sent to NitoMatch and their analyses go to the `data` folder of the project. To keep them elsewhere, for example on a disk with more room:',
        },
        {
          list: [
            '**In the app**: the disk icon at the top right (**Storage**) shows the folder in use and the room left. Give the full path of another folder, then restart NitoMatch.',
            '**With the setup**: `.\\setup.ps1 -DataDir E:\\NitoMatch` or `./setup.sh --data-dir=/mnt/videos/nitomatch`.',
            '**With Docker**: write `NITOMATCH_DATA_DIR=/mnt/videos/nitomatch` in a file named `.env` next to `docker-compose.yml`, then run the command again.',
          ],
        },
        {
          p: 'Plan for about 15 GB for 10 GB of badminton or tennis video (2.7K, 60 frames per second), and up to 25 GB if you analyse only a long part of it. NitoMatch checks the room before sending and before the analysis.',
        },
        {
          note: 'Nothing is moved: the analyses already made stay in the former folder, and come back if you choose it again. The Storage page explains how to take them along.',
        },
      ],
    },
    {
      id: 'docker',
      title: 'Docker',
      blocks: [
        {
          p: 'With an NVIDIA card: on Linux, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html); on Windows, Docker Desktop (WSL2 engine) handles the GPU by itself.',
        },
        {
          p: 'With an AMD card (on Linux): install the AMD driver (`amdgpu`) on the host. Docker passes the card to the container as a device, no toolkit is needed.',
        },
        {
          code: `${CLONE}\ndocker compose --profile nvidia up -d --build   # NVIDIA GPU\ndocker compose --profile rocm   up -d --build   # AMD GPU\ndocker compose --profile cpu    up -d --build   # CPU only`,
          lang: 'bash',
        },
        {
          p: 'Then open http://localhost:8000: the server also serves the interface. Analyses are kept in `./data`, models in a Docker volume (downloaded on first start).',
        },
      ],
    },
    {
      id: 'first',
      title: 'First analysis',
      blocks: [
        {
          list: [
            '**Import** the video (MP4, MOV, MKV, WEBM) from the Badminton page.',
            '**Clip** (optional): keep only the match, without the warm-up.',
            '**Court**: click the 4 court corners (a corner outside the picture goes in the margin around it, then is adjusted to the pixel), then **Snap to lines**; check that the dashed blue net follows the net tape.',
            '**Players**: singles or doubles, detect the players, name them.',
            '**HUD**: start from a template, tune colours, elements and club logo.',
            '**Analysis**: starting score and, if you know it, the final score or the whole score sheet, then **Generate**.',
            '**Results**: HUD video, statistics, rallies (fix a wrongly detected winner, everything is recomputed without re-running detection), coaching by level (beginner, intermediate, advanced) with a game plan per side, and a **3D replay** of any point (free camera, frame by frame, captures, diagrams drawn on the picture, video export). In the video player, the **J** and **K** keys go back and forward 10 seconds.',
          ],
        },
        {
          p: 'Analyses run one after the other. One that takes too long, or was started with the wrong settings, is stopped with **Cancel the analysis** (on its page or in the list): the next one starts, and the steps already finished are kept, so starting it again is faster.',
        },
        { p: 'To practise without a video, try the [demo](/demo).' },
      ],
    },
    {
      id: 'football',
      title: 'Football: first match',
      blocks: [
        {
          list: [
            '**New match**, from the Football page: the videos (one per camera, on this PC or sent from a phone), the two teams and the colour of their shirts or bibs; first names, final score and pitch size if you know them.',
            '**Calibrate** each camera, once per position: link a few marks of the pitch between the plan and the picture.',
            '**Run the analysis**: about an hour for 50 minutes of play with a graphics card. You can close the page; a stopped analysis is taken up where it was.',
            '**Name the players** on their pictures or on the video, and answer a few questions if you like.',
            '**Results**, **Video** (the top view drawn live, the actions one click away) and **Export** (a report, the data, or the match as one file for another computer).',
          ],
        },
        {
          p: 'One fixed camera, high up, that sees the whole pitch is enough; two is better. The videos of the cameras of a five-a-side venue work too: the clock and score shown are read.',
        },
        {
          p: 'Videos on another disk? Give their folder in the `NITOMATCH_VIDEOS` variable before starting NitoMatch: they are offered without being copied.',
        },
        {
          p: 'Prepare on one PC, analyse on another: the **Export** tab of a match gives a file (without the videos) that **Import a match** takes in on the other computer.',
        },
      ],
    },
    {
      id: 'filming',
      title: 'Filming tips',
      blocks: [
        {
          list: [
            '**Fixed** camera, on a tripod, **up high** (stands, balcony): the whole court in frame.',
            'Film in **1080p**: 4K barely improves the analysis but multiplies the computing time.',
            'Main lens (×1) rather than the ultra-wide, which bends the lines.',
            'The shuttle should stay visible on the floor at the end of a rally: that is what tells in from out.',
          ],
        },
      ],
    },
    {
      id: 'trouble',
      title: 'Troubleshooting',
      blocks: [
        {
          table: [
            ['Problem', 'Fix'],
            [
              '“git” is not recognized',
              'Close and reopen PowerShell after step 1 of the Windows install so the PATH is up to date, or run `winget install Git.Git` again and then reopen PowerShell.',
            ],
            [
              'The badge says CPU',
              'PyTorch does not see your graphics card: update its driver, then run `setup` again (see "Graphics cards").',
            ],
            ['“ffmpeg not found”', 'Install ffmpeg and reopen the terminal so the PATH is up to date.'],
            [
              'No shuttle tracking',
              'The TrackNetV3 weights were not downloaded: `python scripts/download_models.py` (from the backend environment).',
            ],
            ['Port 8000 or 5173 in use', 'Close the other app or change the port in `start.ps1` / `start.sh`.'],
            [
              '“Server offline” in the header, or a video that cannot be sent',
              'The analysis server is not answering. It takes a few seconds to start, and the page notices by itself when it is ready. If it stays offline, look at the server window (the one with “uvicorn”): it shows the error. Run `setup` again if the install was interrupted.',
            ],
            [
              'Slow video encoding',
              'The graphics card’s encoder needs a recent driver; otherwise the CPU (libx264) is used automatically.',
            ],
          ],
        },
        { p: 'Still stuck? Open an [issue on GitHub](' + REPO_URL + '/issues) with the error message.' },
      ],
    },
    {
      id: 'contribute',
      title: 'Contributing',
      blocks: [
        {
          p:
            'NitoMatch is open source (AGPL-3.0 licence). Contributions go through reviewed pull requests: see [CONTRIBUTING.md](' +
            REPO_URL +
            '/blob/main/CONTRIBUTING.md). To add a sport, start with [the multi-sport architecture](' +
            REPO_URL +
            '/blob/main/docs/architecture.md).',
        },
      ],
    },
  ],
}
