package main

import (
	"log"
	"os"
	"os/exec"
	"path/filepath"
)

func runBinary(binPath string) error {
	log.Printf("▶ Запуск: %s", binPath)
	cmd := exec.Command(binPath)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

// binaryDir возвращает директорию, в которой лежит сам бинарник.
// Работает одинаково и при go run, и при запуске скомпилированного файла.
func binaryDir() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	exe, err = filepath.EvalSymlinks(exe)
	if err != nil {
		return "", err
	}
	return filepath.Dir(exe), nil
}

// projectRoot возвращает корень проекта (на уровень выше docs_parser)
func projectRoot() (string, error) {
	dir, err := binaryDir()
	if err != nil {
		return "", err
	}
	return filepath.Dir(dir), nil
}

func main() {
	log.Println("==================================================")
	log.Println("Запуск пайплайна обновления базы знаний")
	log.Println("==================================================")

	binDir, err := binaryDir()
	if err != nil {
		log.Fatalf("Не удалось определить расположение бинарника: %v", err)
	}

	rootDir, err := projectRoot()
	if err != nil {
		log.Fatalf("Не удалось определить корень проекта: %v", err)
	}

	// 1. Парсер ФСТЭК
	log.Println("\n[1/4] Обработка документов ФСТЭК...")
	fstecBin := filepath.Join(binDir, "fstec-parser")
	if err := runBinary(fstecBin); err != nil {
		log.Fatalf("⚠ Ошибка в fstec-parser: %v", err)
	}
	log.Println("✓ Документы ФСТЭК успешно обработаны.")

	// 2. Парсер ГОСТов
	log.Println("\n[2/4] Обработка документов ГОСТ...")
	gostBin := filepath.Join(binDir, "gost-parser")
	if err := runBinary(gostBin); err != nil {
		log.Fatalf("⚠ Ошибка в gost-parser: %v", err)
	}
	log.Println("✓ Документы ГОСТ успешно обработаны.")

	// 3. Парсер ФСБ
	log.Println("\n[3/4] Обработка документов ФСБ...")
	fsbBin := filepath.Join(binDir, "fsb-parser")
	if err := runBinary(fsbBin); err != nil {
		log.Fatalf("⚠ Ошибка в fsb-parser: %v", err)
	}
	log.Println("✓ Документы ФСБ успешно обработаны.")

	// 4. Python-скрипт ingest.py
	log.Println("\n[4/4] Обновление векторной базы данных (ingest.py)...")
	ingestScript := filepath.Join(rootDir, "ingest.py")
	if _, err := os.Stat(ingestScript); os.IsNotExist(err) {
		log.Fatalf("⚠ Скрипт ingest.py не найден по пути: %s", ingestScript)
	}

	// Определяем интерпретатор Python
	pythonBin := os.Getenv("PYTHON_BIN")
	if pythonBin == "" {
		pythonBin = "python3"
	}

	cmd := exec.Command(pythonBin, ingestScript)
	cmd.Dir = rootDir
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		log.Fatalf("⚠ Ошибка выполнения ingest.py: %v", err)
	}
	log.Println("Векторная база данных успешно обновлена.")

	log.Println("==================================================")
	log.Println("Все этапы завершены успешно!")
	log.Println("==================================================")
}
