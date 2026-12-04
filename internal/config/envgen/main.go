//go:build ignore

// envgen prints every environment key of the config with its default: the
// bare list cmd/.env.example is checked against (it adds the comments).
//
//	go run internal/config/envgen/main.go
package main

import (
	"fmt"
	"reflect"
	"strings"
	"time"

	"github.com/angels-you/air/internal/config"
)

func main() {
	walk(reflect.ValueOf(config.Defaults()).Elem(), "")
}

func walk(v reflect.Value, prefix string) {
	t := v.Type()
	for i := range t.NumField() {
		f := t.Field(i)
		if !f.IsExported() {
			continue
		}
		fv := v.Field(i)
		if fv.Kind() == reflect.Struct && fv.Type() != reflect.TypeOf(time.Duration(0)) {
			p := f.Tag.Get("prefix")
			if p != "" {
				fmt.Println()
			}
			walk(fv, prefix+p)
			continue
		}
		key := f.Tag.Get("env")
		if key == "" {
			continue
		}
		fmt.Printf("%s%s=%s\n", prefix, key, value(fv))
	}
}

func value(v reflect.Value) string {
	switch x := v.Interface().(type) {
	case time.Duration:
		if x == 0 {
			return ""
		}
		return x.String()
	case []string:
		return strings.Join(x, ",")
	case bool:
		return fmt.Sprint(x)
	case string:
		return x
	}
	if v.IsZero() {
		return "0"
	}
	return fmt.Sprint(v.Interface())
}
