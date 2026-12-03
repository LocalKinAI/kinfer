package metalengine

import "fmt"

// RoomError is why kinMetal did not start a model it could read: the GPU had
// too little free when it was asked to.
type RoomError struct{ Need, Free uint64 }

func (e RoomError) Error() string {
	return fmt.Sprintf("kinMetal needs about %.1f GB of the GPU and %.1f GB is free", float64(e.Need)/1e9, float64(e.Free)/1e9)
}
